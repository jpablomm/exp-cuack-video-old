"""LangGraph workflow for video generation.

Architecture:
    analyze_site → plan_shots → execute_shots → apply_cinematography
                                                      ↓
    upload_video ← render_video ← synthesize_audio ← generate_narration
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

from video_generator.config import get_settings
from video_generator.models.video_job import VideoJob, VideoJobStatus
from video_generator.models.shot import Shot, CinematographyEffect
from video_generator.models.narration import NarrationScript, NarrationSegment
from video_generator.models.overlay import (
    VideoOverlays,
    Overlay,
    OverlayType,
    OverlayPosition,
    OverlayStyle,
)
from video_generator.models.site_model import SiteModel, ShotPlan
from video_generator.models.brand_colors import BrandColors
from video_generator.models.agent_results import NarrationScriptResult
from video_generator.utils.pydantic_agent import create_agent, run_with_retry
from video_generator.utils.logfire_config import instrument_workflow

logger = logging.getLogger(__name__)
settings = get_settings()


# ==================== Workflow State ====================


class VideoGenerationState(TypedDict):
    """State for video generation workflow."""

    job: VideoJob

    # Site analysis (new architecture)
    site_model: SiteModel | None
    shot_plan: ShotPlan | None

    # Execution results
    shots: list[Shot]
    element_positions: dict[str, dict[str, int]]  # element_id -> {x, y, width, height}
    cursor_positions: list[tuple[int, int]]

    # Overlays and effects
    video_overlays: VideoOverlays | None

    # Narration and audio
    narration_script: NarrationScript | None
    audio_path: str | None

    # Output
    video_path: str | None
    video_url: str | None

    # Control flow
    error: str | None
    next: str


# ==================== System Prompts ====================


NARRATION_GENERATOR_PROMPT = """You are a professional voiceover scriptwriter for product demo videos.

Given a shot plan, write natural, engaging narration for each shot.

## CRITICAL: Duration Constraints
- Each shot has a duration in seconds shown in parentheses
- You MUST respect the max words limit for each shot
- At 180 words/minute speaking rate: 1 second ≈ 3 words
- Example: A 3.0s shot can have max ~9 words

## Guidelines
- Use active voice and present tense
- Sound natural, not robotic
- Explain what's happening and why it matters
- Be concise - shorter is better
- Avoid filler words

The narration must fit within the shot's duration when spoken at normal pace.
"""


# ==================== Workflow Class ====================


class VideoGenerationWorkflow:
    """LangGraph workflow for generating demo videos.

    New architecture uses SiteModel for element-based planning:
    1. analyze_site: Build SiteModel with element registry
    2. plan_shots: Plan using element IDs (1 LLM call)
    3. execute_shots: Look up locators, capture frames (0 LLM calls)
    4. apply_cinematography: Add visual effects
    5. apply_overlays: Add intro/outro cards
    6. generate_narration: Write voiceover script
    7. synthesize_audio: TTS
    8. render_video: FFmpeg
    9. upload_video: GCS or local
    """

    def __init__(self):
        """Initialize the workflow."""
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(VideoGenerationState)

        # Add nodes
        workflow.add_node("analyze_site", self._analyze_site)
        workflow.add_node("plan_shots", self._plan_shots)
        workflow.add_node("execute_shots", self._execute_shots)
        workflow.add_node("apply_cinematography", self._apply_cinematography)
        workflow.add_node("apply_overlays", self._apply_overlays)
        workflow.add_node("generate_narration", self._generate_narration)
        workflow.add_node("synthesize_audio", self._synthesize_audio)
        workflow.add_node("render_video", self._render_video)
        workflow.add_node("upload_video", self._upload_video)
        workflow.add_node("handle_error", self._handle_error)

        # Set entry point
        workflow.set_entry_point("analyze_site")

        # Add edges with error handling
        workflow.add_conditional_edges(
            "analyze_site",
            lambda s: "error" if s.get("error") else "plan",
            {"plan": "plan_shots", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "plan_shots",
            lambda s: "error" if s.get("error") else "execute",
            {"execute": "execute_shots", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "execute_shots",
            lambda s: "error" if s.get("error") else "cinematography",
            {"cinematography": "apply_cinematography", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "apply_cinematography",
            lambda s: "error" if s.get("error") else "overlays",
            {"overlays": "apply_overlays", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "apply_overlays",
            lambda s: "error" if s.get("error") else "narration",
            {"narration": "generate_narration", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "generate_narration",
            lambda s: "error" if s.get("error") else "synthesize",
            {"synthesize": "synthesize_audio", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "synthesize_audio",
            lambda s: "error" if s.get("error") else "render",
            {"render": "render_video", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "render_video",
            lambda s: "error" if s.get("error") else "upload",
            {"upload": "upload_video", "error": "handle_error"},
        )

        workflow.add_edge("upload_video", END)
        workflow.add_edge("handle_error", END)

        return workflow.compile()

    # ==================== Workflow Nodes ====================

    @instrument_workflow("analyze_site")
    async def _analyze_site(self, state: VideoGenerationState) -> VideoGenerationState:
        """Analyze the website and build SiteModel with element registry.

        This is the key optimization - we build a complete understanding of
        the site upfront, including all interactive elements with their
        Playwright locators.
        """
        job = state["job"]
        job.update_status(VideoJobStatus.PLANNING, progress=5)
        job.current_step = "Analyzing website structure..."

        logger.info(f"Analyzing site for job {job.id}: {job.config.url}")

        try:
            from video_generator.services.site_analyzer import SiteAnalyzer

            analyzer = SiteAnalyzer(max_pages=5, max_depth=2)
            site_model = await analyzer.analyze(
                url=job.config.url,
                goal=job.config.goal,
                cookies=job.config.cookies,
            )

            state["site_model"] = site_model
            job.update_status(VideoJobStatus.PLANNING, progress=15)

            logger.info(
                f"Site analysis complete: {site_model.total_pages} pages, "
                f"{site_model.total_elements} elements, {site_model.total_forms} forms"
            )

        except Exception as e:
            logger.error(f"Site analysis failed: {e}")
            state["error"] = f"Site analysis failed: {e}"

        return state

    @instrument_workflow("plan_shots")
    async def _plan_shots(self, state: VideoGenerationState) -> VideoGenerationState:
        """Plan video shots using element IDs from SiteModel.

        Single LLM call - no action parsing needed!
        """
        job = state["job"]
        job.update_status(VideoJobStatus.PLANNING, progress=20)
        job.current_step = "Planning video shots..."

        logger.info(f"Planning shots for job {job.id}")

        try:
            from video_generator.services.shot_planner import ShotPlanner

            site_model = state["site_model"]
            if not site_model:
                raise ValueError("Site model not available")

            planner = ShotPlanner(reasoning_effort=settings.gpt5_reasoning_effort)
            shot_plan = await planner.plan(
                site_model=site_model,
                goal=job.config.goal,
                max_shots=job.config.max_shots,
            )

            state["shot_plan"] = shot_plan
            job.update_status(VideoJobStatus.PLANNING, progress=30)

            # Store debug info for troubleshooting
            site_model = state["site_model"]
            job.debug_info = {
                "site_model": {
                    "base_url": site_model.base_url,
                    "total_pages": site_model.total_pages,
                    "total_elements": site_model.total_elements,
                    "pages": [
                        {
                            "url": p.url,
                            "page_type": p.page_type.value,
                            "elements": [
                                {"id": e.id, "role": e.role.value, "name": e.name[:50]}
                                for e in p.elements[:20]  # Limit for brevity
                            ]
                        }
                        for p in site_model.pages
                    ]
                },
                "shot_plan": {
                    "summary": shot_plan.summary,
                    "shots": [
                        {
                            "sequence": s.sequence,
                            "page_url": s.page_url,
                            "description": s.description,
                            "actions": [
                                {"type": a.type.value, "element_id": a.element_id, "value": a.value}
                                for a in s.actions
                            ]
                        }
                        for s in shot_plan.shots
                    ]
                }
            }

            logger.info(f"Planned {len(shot_plan.shots)} shots")

        except Exception as e:
            logger.error(f"Shot planning failed: {e}")
            state["error"] = f"Shot planning failed: {e}"

        return state

    @instrument_workflow("execute_shots")
    async def _execute_shots(self, state: VideoGenerationState) -> VideoGenerationState:
        """Execute planned shots and capture frames.

        No LLM calls - just look up locators from SiteModel registry.
        """
        job = state["job"]
        job.update_status(VideoJobStatus.CAPTURING, progress=35)
        job.current_step = "Capturing video frames..."

        logger.info(f"Executing shots for job {job.id}")

        try:
            from video_generator.services.shot_executor import ShotExecutor

            site_model = state["site_model"]
            shot_plan = state["shot_plan"]

            if not site_model or not shot_plan:
                raise ValueError("Site model or shot plan not available")

            executor = ShotExecutor()
            shots, element_positions, cursor_positions = await executor.execute_all(
                shot_plan=shot_plan,
                site_model=site_model,
                job_id=job.id,
                cookies=job.config.cookies,
            )

            state["shots"] = shots
            state["element_positions"] = element_positions
            state["cursor_positions"] = cursor_positions

            # Store shot list in job
            job.shot_list = [s.model_dump() for s in shots]
            job.update_status(VideoJobStatus.CAPTURING, progress=50)

            total_frames = sum(len(s.frames) for s in shots)
            logger.info(f"Captured {total_frames} frames across {len(shots)} shots")

        except Exception as e:
            logger.error(f"Shot execution failed: {e}")
            state["error"] = f"Shot execution failed: {e}"

        return state

    @instrument_workflow("apply_cinematography")
    async def _apply_cinematography(self, state: VideoGenerationState) -> VideoGenerationState:
        """Apply cinematography effects: zoom, highlights, cursor animation.

        P0 Fixes:
        - Always processes shots for cursor timeline and auto-zoom
        - Cursor animation uses real action positions, not hardcoded paths
        - Auto-zoom is applied during click/type/hover actions
        """
        job = state["job"]
        job.update_status(VideoJobStatus.CAPTURING, progress=52)
        job.current_step = "Applying visual effects..."

        logger.info(f"Applying cinematography for job {job.id}")

        try:
            from video_generator.services.cinematography import CinematographyService

            cinematography = CinematographyService()
            element_positions = state.get("element_positions", {})

            shots_with_effects = 0
            shots_with_cursor = 0
            shots_with_zoom = 0

            for shot in state["shots"]:
                # P0 Fix: Always apply effects to process cursor_timeline and auto_zoom_targets
                # The new apply_effects handles cursor and zoom even without shot.effects
                await cinematography.apply_effects(
                    shot=shot,
                    element_positions=element_positions,
                )

                # Track what was applied
                if shot.effects:
                    shots_with_effects += 1
                if shot.cursor_timeline:
                    shots_with_cursor += 1
                if shot.auto_zoom_targets:
                    shots_with_zoom += 1

            job.update_status(VideoJobStatus.CAPTURING, progress=55)
            logger.info(
                f"✅ Cinematography applied: {shots_with_effects} with effects, "
                f"{shots_with_cursor} with cursor, {shots_with_zoom} with auto-zoom"
            )

        except Exception as e:
            logger.warning(f"Cinematography failed: {e}, continuing without effects")

        return state

    @instrument_workflow("apply_overlays")
    async def _apply_overlays(self, state: VideoGenerationState) -> VideoGenerationState:
        """Apply visual overlays: logo animation, step labels, watermark.

        Phase 1 changes:
        - Replaced static intro/outro cards with animated logo reveal
        - Added logo watermark on final frames
        - Kept step labels for in-demo context
        """
        job = state["job"]
        job.update_status(VideoJobStatus.OVERLAYING, progress=56)
        job.current_step = "Adding visual overlays..."

        logger.info(f"Applying overlays for job {job.id}")

        shots = state["shots"]

        try:
            # Get brand colors and logo from site model
            site_model = state.get("site_model")
            brand_colors = site_model.brand_colors if site_model else None

            logo_url = None
            accent_color = settings.overlay_accent_color

            if brand_colors:
                logo_url = brand_colors.get_logo_url()
                if brand_colors.has_usable_colors():
                    accent_color = brand_colors.get_accent_color(default=accent_color)

            # === Logo Animation (replaces static intro card) ===
            if settings.enable_logo_animation and logo_url:
                from video_generator.services.logo_animation import LogoAnimationService

                logo_service = LogoAnimationService()
                logo_intro = await logo_service.create_logo_intro(
                    logo_url=logo_url,
                    accent_color=accent_color,
                    duration_ms=settings.logo_animation_duration_ms,
                )

                if logo_intro:
                    # IMPORTANT: Do NOT modify existing shot sequences!
                    # Logo intro is a synthetic shot (sequence=0) that should be filtered
                    # out during narration/audio processing.
                    logo_intro.sequence = 0  # Mark as synthetic
                    shots.insert(0, logo_intro)
                    logger.info(f"Added logo animation intro (sequence=0, synthetic)")

            # === Step Labels (during demo) ===
            if settings.enable_step_labels:
                from video_generator.services.overlay_service import OverlayService

                overlay_service = OverlayService()
                video_overlays = self._build_video_overlays(job, brand_colors=brand_colors)
                state["video_overlays"] = video_overlays

                if video_overlays.show_step_numbers:
                    shots = await overlay_service.apply_overlays(
                        shots=shots,
                        video_overlays=video_overlays,
                    )
                    logger.info("Applied step labels to shots")

            # === Logo Watermark (on final frames, replaces outro card) ===
            if settings.enable_logo_watermark and logo_url:
                from video_generator.services.logo_animation import LogoAnimationService

                logo_service = LogoAnimationService()
                shots = await logo_service.apply_logo_watermark(
                    shots=shots,
                    logo_url=logo_url,
                    duration_ms=settings.logo_watermark_duration_ms,
                    opacity=settings.logo_watermark_opacity,
                )
                logger.info(f"Added logo watermark to final {settings.logo_watermark_duration_ms}ms")

            state["shots"] = shots
            job.update_status(VideoJobStatus.OVERLAYING, progress=58)

        except Exception as e:
            logger.warning(f"Overlay failed: {e}, continuing without overlays")
            import traceback
            traceback.print_exc()

        return state

    def _build_video_overlays(
        self,
        job: VideoJob,
        brand_colors: BrandColors | None = None,
    ) -> VideoOverlays:
        """Build VideoOverlays configuration for in-demo overlays.

        Note: Static intro/outro cards are DEPRECATED. We now use:
        - Logo animation for intro (handled separately)
        - Logo watermark for outro (handled separately)
        - This method only configures step labels and other in-demo overlays.

        Args:
            job: Video job with overlay configuration
            brand_colors: Brand colors extracted from the site (optional)

        Returns:
            VideoOverlays configuration with styling
        """
        overlay_config = job.config.overlays

        # Build accent color with priority:
        # 1. User-specified accent_color in job config
        # 2. Brand colors from site (if use_site_colors enabled)
        # 3. Default from settings
        accent_color = overlay_config.accent_color

        if overlay_config.use_site_colors and brand_colors:
            if not accent_color and brand_colors.has_usable_colors():
                accent_color = brand_colors.get_accent_color(default=settings.overlay_accent_color)
                logger.info(f"🎨 Using site brand color for overlays: {accent_color}")

        default_style = OverlayStyle(
            accent_color=accent_color or settings.overlay_accent_color,
            background_color=overlay_config.background_color or settings.overlay_background_color,
            text_color=overlay_config.text_color or settings.overlay_text_color,
            font_family=settings.overlay_font_family,
        )

        # No intro/outro cards - we use logo animation instead
        return VideoOverlays(
            job_id=job.id,
            intro=None,  # Replaced by logo animation
            outro=None,  # Replaced by logo watermark
            show_step_numbers=overlay_config.enable_step_labels and settings.enable_step_labels,
            show_progress_bar=overlay_config.enable_progress_bar and settings.enable_progress_bar,
            default_style=default_style,
        )

    @instrument_workflow("generate_narration")
    async def _generate_narration(self, state: VideoGenerationState) -> VideoGenerationState:
        """Generate narration script using AI."""
        job = state["job"]
        job.update_status(VideoJobStatus.NARRATING, progress=60)
        job.current_step = "Generating narration script..."

        logger.info(f"Generating narration for job {job.id}")

        try:
            agent = create_agent(
                result_type=NarrationScriptResult,
                system_prompt=NARRATION_GENERATOR_PROMPT,
                reasoning_effort="low",  # Narration is simpler
            )

            # SYNC FIX: Calculate max words based on shot duration (3 words/second)
            shots_desc = "\n".join([
                f"Shot {s.sequence}: {s.description} ({s.duration_ms / 1000:.1f}s, max ~{int(s.duration_ms / 1000 * 3)} words)"
                for s in state["shots"]
            ])

            prompt = f"""Write narration for this product demo video:

**Goal:** {job.config.goal}

**Shots:**
{shots_desc}

IMPORTANT: Each shot has a duration and max word count. At ~180 words/minute (3 words/second),
you MUST stay within the word limits to avoid audio overlapping into the next shot.
"""

            result = await run_with_retry(agent, prompt)

            script = NarrationScript(
                job_id=job.id,
                voice_id=job.config.voice_id,
            )

            # Filter out synthetic shots (sequence <= 0, e.g., logo intro)
            # These don't need narration
            all_shots = state["shots"]
            shots = [s for s in all_shots if s.sequence > 0]
            synthetic_count = len(all_shots) - len(shots)

            # Debug logging
            logger.info(
                f"📊 Narration alignment debug: "
                f"All shots={len(all_shots)}, Synthetic={synthetic_count}, For narration={len(shots)}"
            )

            # Use positional matching instead of relying on AI's shot_sequence values
            # The AI returns segments in order, so segments[0] is for shots[0], etc.
            for i, seg_result in enumerate(result.segments):
                if i >= len(shots):
                    logger.warning(f"AI returned more segments ({len(result.segments)}) than shots ({len(shots)})")
                    break

                shot = shots[i]
                segment = NarrationSegment.from_text(
                    shot_sequence=shot.sequence,  # Use actual shot sequence, not AI's
                    text=seg_result.text,
                )
                script.add_segment(segment)

                # Update shot with narration text
                shot.narration_text = seg_result.text
                logger.debug(f"Assigned narration to shot {shot.sequence}: {seg_result.text[:50]}...")

            if len(result.segments) < len(shots):
                logger.warning(
                    f"AI returned fewer segments ({len(result.segments)}) than shots ({len(shots)}). "
                    f"Shots {len(result.segments)+1}-{len(shots)} will have no narration."
                )

            state["narration_script"] = script
            job.narration_script = script.model_dump()
            job.update_status(VideoJobStatus.NARRATING, progress=70)

            logger.info(f"Generated narration: {script.total_word_count} words")

        except Exception as e:
            logger.error(f"Narration generation failed: {e}")
            state["error"] = f"Narration generation failed: {e}"

        return state

    @instrument_workflow("synthesize_audio")
    async def _synthesize_audio(self, state: VideoGenerationState) -> VideoGenerationState:
        """Synthesize audio using TTS.

        SYNC FIX: Passes shot durations to TTS service so each audio segment
        is padded with silence to match its corresponding shot duration.
        """
        job = state["job"]
        job.update_status(VideoJobStatus.SYNTHESIZING, progress=75)
        job.current_step = "Synthesizing voiceover..."

        logger.info(f"Synthesizing audio for job {job.id}")

        try:
            from video_generator.services.tts_service import TTSService

            tts = TTSService()
            script = state["narration_script"]

            # Filter out synthetic shots (sequence <= 0, e.g., logo intro)
            # These don't have audio and shouldn't affect sync
            all_shots = state["shots"]
            shots = [s for s in all_shots if s.sequence > 0]
            synthetic_count = len(all_shots) - len(shots)

            # Debug logging
            logger.info(
                f"📊 Audio sync debug: "
                f"All shots={len(all_shots)}, Synthetic={synthetic_count}, For audio={len(shots)}"
            )

            # SYNC FIX: Extract shot durations for audio-video synchronization
            # Only use durations from real shots, not synthetic ones
            shot_durations = [shot.duration_ms for shot in shots]

            audio_path = await tts.synthesize_script(
                script,
                job.id,
                shot_durations=shot_durations,
            )

            state["audio_path"] = audio_path
            job.audio_path = audio_path
            job.update_status(VideoJobStatus.SYNTHESIZING, progress=85)

            logger.info(f"Audio synthesized: {audio_path}")

        except Exception as e:
            logger.error(f"Audio synthesis failed: {e}")
            state["error"] = f"Audio synthesis failed: {e}"

        return state

    @instrument_workflow("render_video")
    async def _render_video(self, state: VideoGenerationState) -> VideoGenerationState:
        """Render final video with FFmpeg."""
        job = state["job"]
        job.update_status(VideoJobStatus.RENDERING, progress=88)
        job.current_step = "Rendering video..."

        logger.info(f"Rendering video for job {job.id}")

        try:
            from video_generator.services.video_renderer import VideoRenderer

            renderer = VideoRenderer()

            video_path = await renderer.render(
                job_id=job.id,
                shots=state["shots"],
                audio_path=state["audio_path"],
            )

            state["video_path"] = video_path
            job.video_path = video_path
            job.update_status(VideoJobStatus.RENDERING, progress=95)

            logger.info(f"Video rendered: {video_path}")

        except Exception as e:
            logger.error(f"Video rendering failed: {e}")
            state["error"] = f"Video rendering failed: {e}"

        return state

    @instrument_workflow("upload_video")
    async def _upload_video(self, state: VideoGenerationState) -> VideoGenerationState:
        """Upload video to GCS or save locally."""
        job = state["job"]
        job.update_status(VideoJobStatus.UPLOADING, progress=98)
        job.current_step = "Finalizing video..."

        logger.info(f"Finalizing video for job {job.id}")

        try:
            import shutil
            from pathlib import Path

            total_duration = sum(s.duration_ms for s in state["shots"]) / 1000

            if settings.use_gcs:
                from video_generator.services.gcs_storage import GCSStorageService

                gcs = GCSStorageService()
                gcs_path = gcs.upload_video(state["video_path"], job.id)
                video_url = gcs.get_signed_url(gcs_path)

                logger.info(f"Video uploaded to GCS: {video_url}")
            else:
                local_dir = Path(settings.local_video_dir)
                local_dir.mkdir(parents=True, exist_ok=True)

                video_filename = f"{job.id}.mp4"
                local_path = local_dir / video_filename
                shutil.copy(state["video_path"], local_path)

                video_url = f"http://{settings.host}:{settings.port}/videos/{video_filename}"

                logger.info(f"Video saved locally: {local_path}")

            state["video_url"] = video_url
            job.complete(video_url, total_duration)

        except Exception as e:
            logger.error(f"Video upload failed: {e}")
            state["error"] = f"Video upload failed: {e}"

        return state

    @instrument_workflow("handle_error")
    async def _handle_error(self, state: VideoGenerationState) -> VideoGenerationState:
        """Handle workflow errors."""
        job = state["job"]
        error = state.get("error", "Unknown error")

        logger.error(f"Workflow error for job {job.id}: {error}")
        job.fail(error)

        return state

    # ==================== Public Interface ====================

    async def run(self, job: VideoJob) -> VideoJob:
        """Run the video generation workflow.

        Args:
            job: VideoJob instance

        Returns:
            Updated VideoJob with results
        """
        initial_state: VideoGenerationState = {
            "job": job,
            "site_model": None,
            "shot_plan": None,
            "shots": [],
            "element_positions": {},
            "cursor_positions": [],
            "video_overlays": None,
            "narration_script": None,
            "audio_path": None,
            "video_path": None,
            "video_url": None,
            "error": None,
            "next": "analyze_site",
        }

        logger.info(f"Starting video generation workflow for job {job.id}")

        final_state = await self.graph.ainvoke(initial_state)

        return final_state["job"]
