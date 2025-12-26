"""FastAPI server for video generation service."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import logfire
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from video_generator.config import get_settings
from video_generator.models import VideoJob, VideoJobConfig, VideoJobStatus
from video_generator.models.video_job import OverlayConfig
from video_generator.storage import get_job_store, shutdown_job_store
from video_generator.utils.logfire_config import configure_logfire

logger = logging.getLogger(__name__)
settings = get_settings()


# ==================== Request/Response Models ====================


class OverlayOptions(BaseModel):
    """Request model for overlay configuration."""

    # DEPRECATED: Static intro/outro cards are replaced by logo animation
    enable_intro: bool = Field(default=False, description="DEPRECATED: Use logo animation instead")
    enable_outro: bool = Field(default=False, description="DEPRECATED: Use logo watermark instead")
    enable_step_labels: bool = Field(default=True, description="Show step number labels")
    enable_progress_bar: bool = Field(default=False, description="Show progress bar")
    enable_captions: bool = Field(default=False, description="Show captions from narration")

    # Brand color extraction
    use_site_colors: bool = Field(
        default=True,
        description="Auto-extract brand colors from website for overlay styling",
    )

    # Custom content
    intro_title: str | None = Field(default=None, description="Custom intro title")
    intro_subtitle: str | None = Field(default=None, description="Custom intro subtitle")
    outro_title: str | None = Field(default=None, description="Custom outro title")
    outro_subtitle: str | None = Field(default=None, description="Custom outro subtitle")

    # Style (overrides extracted brand colors when set)
    accent_color: str | None = Field(default=None, description="Accent color (e.g., #3B82F6)")
    background_color: str | None = Field(default=None, description="Overlay background color")
    text_color: str | None = Field(default=None, description="Text color")


class VideoGenerateRequest(BaseModel):
    """Request model for video generation."""

    url: str = Field(..., description="URL of the page to record")
    goal: str = Field(..., description="Description of what to demonstrate in the video")
    voice_id: str = Field(default="alloy", description="TTS voice ID")
    resolution: str = Field(default="1080p", description="Video resolution")
    cookies: list[dict] | None = Field(default=None, description="Cookies for authentication")
    max_shots: int = Field(default=20, ge=1, le=50, description="Maximum number of shots")

    # Overlay configuration
    overlays: OverlayOptions | None = Field(
        default=None,
        description="Overlay configuration (intro, outro, step labels, etc.)"
    )


class VideoJobResponse(BaseModel):
    """Response model for video job status."""

    job_id: str = Field(..., description="Unique job identifier")
    status: str = Field(..., description="Job status")
    progress: int = Field(default=0, description="Progress percentage (0-100)")
    current_step: str | None = Field(default=None, description="Current processing step")
    video_url: str | None = Field(default=None, description="Signed GCS URL when complete")
    duration_seconds: float | None = Field(default=None, description="Video duration")
    error: str | None = Field(default=None, description="Error message if failed")
    created_at: str = Field(..., description="Job creation timestamp")


class VideoListResponse(BaseModel):
    """Response model for listing video jobs."""

    jobs: list[VideoJobResponse]
    total: int


# ==================== Helpers ====================


def job_to_response(job: VideoJob) -> VideoJobResponse:
    """Convert VideoJob to API response."""
    return VideoJobResponse(
        job_id=job.id,
        status=job.status.value,
        progress=job.progress,
        current_step=job.current_step,
        video_url=job.video_url,
        duration_seconds=job.duration_seconds,
        error=job.error,
        created_at=job.created_at.isoformat(),
    )


# ==================== Background Processing ====================


async def process_video_job(job_id: str) -> None:
    """Process a video generation job in the background.

    Args:
        job_id: Job ID to process
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        logger.error(f"Job {job_id} not found")
        return

    logger.info(f"Starting video generation for job {job_id}")

    try:
        # Import here to avoid circular imports
        from video_generator.workflows.video_generation import VideoGenerationWorkflow

        # Create and run workflow
        workflow = VideoGenerationWorkflow()
        await workflow.run(job)

        logger.info(f"Video generation completed for job {job_id}")

    except Exception as e:
        logger.error(f"Video generation failed for job {job_id}: {e}")
        job.fail(str(e))

    finally:
        # Update job in storage
        await job_store.save(job)


# ==================== Application Lifecycle ====================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Configure Logfire observability
    configure_logfire(settings)

    # Initialize job store
    job_store = await get_job_store()
    logger.info(f"Job store initialized: {type(job_store).__name__}")

    logger.info(f"Starting video-generator service on port {settings.port}")
    logger.info(f"Environment: {settings.node_env}")
    logger.info(f"Video resolution: {settings.video_resolution}")
    logger.info(f"LLM model: {settings.default_llm_model}")

    # Log storage mode
    if settings.use_gcs:
        logger.info(f"Video storage: GCS ({settings.gcs_bucket_name})")
    else:
        # Create local video directory
        local_dir = Path(settings.local_video_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Video storage: Local ({local_dir.absolute()})")

    yield

    # Cleanup browser service
    try:
        from video_generator.services.browser_service import shutdown_browser_service
        await shutdown_browser_service()
    except Exception as e:
        logger.warning(f"Error shutting down browser service: {e}")

    # Cleanup job store
    try:
        await shutdown_job_store()
    except Exception as e:
        logger.warning(f"Error shutting down job store: {e}")

    logger.info("Shutting down video-generator service")


# ==================== FastAPI App ====================


app = FastAPI(
    title="Video Generator Service",
    description="AI-powered demo video generation service using LangGraph",
    version="1.0.0",
    lifespan=lifespan,
)

# Logfire FastAPI instrumentation
logfire.instrument_fastapi(app)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.is_development else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Health Check ====================


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    job_store = await get_job_store()
    all_jobs = await job_store.list_all()
    active_jobs = len([j for j in all_jobs if j.status not in [
        VideoJobStatus.COMPLETED, VideoJobStatus.FAILED, VideoJobStatus.CANCELLED
    ]])

    return {
        "status": "ok",
        "service": "video-generator",
        "version": "1.0.0",
        "resolution": settings.video_resolution,
        "storage": type(job_store).__name__,
        "active_jobs": active_jobs,
    }


# ==================== Video Generation Endpoints ====================


@app.post("/api/videos/generate", response_model=VideoJobResponse)
async def generate_video(
    request: VideoGenerateRequest,
    background_tasks: BackgroundTasks,
):
    """Start a new video generation job.

    Args:
        request: Video generation request with URL and goal
        background_tasks: FastAPI background tasks

    Returns:
        Job response with job_id for tracking
    """
    # Generate job ID
    job_id = f"vid_{int(datetime.utcnow().timestamp() * 1000)}"

    # Build overlay config from request or use defaults
    overlay_config = OverlayConfig()
    if request.overlays:
        overlay_config = OverlayConfig(
            enable_intro=request.overlays.enable_intro,
            enable_outro=request.overlays.enable_outro,
            enable_step_labels=request.overlays.enable_step_labels,
            enable_progress_bar=request.overlays.enable_progress_bar,
            enable_captions=request.overlays.enable_captions,
            use_site_colors=request.overlays.use_site_colors,
            intro_title=request.overlays.intro_title,
            intro_subtitle=request.overlays.intro_subtitle,
            outro_title=request.overlays.outro_title,
            outro_subtitle=request.overlays.outro_subtitle,
            accent_color=request.overlays.accent_color,
            background_color=request.overlays.background_color,
            text_color=request.overlays.text_color,
        )

    # Create job config
    config = VideoJobConfig(
        url=request.url,
        goal=request.goal,
        voice_id=request.voice_id,
        resolution=request.resolution,
        cookies=request.cookies,
        max_shots=request.max_shots,
        overlays=overlay_config,
    )

    # Create job
    job = VideoJob(
        id=job_id,
        config=config,
    )

    # Store job
    job_store = await get_job_store()
    await job_store.save(job)

    logger.info(f"Created video job {job_id} for URL: {request.url}")

    # Start background processing
    background_tasks.add_task(process_video_job, job_id)

    return job_to_response(job)


@app.get("/api/videos/{job_id}", response_model=VideoJobResponse)
async def get_video_job(job_id: str):
    """Get video job status.

    Args:
        job_id: Job identifier

    Returns:
        Job status and details
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return job_to_response(job)


@app.get("/api/videos/{job_id}/debug")
async def get_video_job_debug(job_id: str):
    """Get debug info for a video job.

    Returns the site model and shot plan to help understand
    what elements were found and what actions were planned.

    Args:
        job_id: Job identifier

    Returns:
        Debug info including site_model and shot_plan
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": job.id,
        "status": job.status.value,
        "config": {
            "url": job.config.url,
            "goal": job.config.goal,
        },
        "debug_info": job.debug_info,
        "error": job.error,
    }


@app.get("/api/videos", response_model=VideoListResponse)
async def list_video_jobs(
    limit: int = 20,
    offset: int = 0,
    status: str | None = None,
):
    """List video jobs with pagination.

    Args:
        limit: Maximum number of jobs to return
        offset: Number of jobs to skip
        status: Filter by status (optional)

    Returns:
        List of video jobs
    """
    job_store = await get_job_store()
    all_jobs = await job_store.list_all()

    # Filter by status if provided
    filtered_jobs = all_jobs
    if status:
        try:
            status_enum = VideoJobStatus(status)
            filtered_jobs = [j for j in filtered_jobs if j.status == status_enum]
        except ValueError:
            pass

    # Sort by creation time (newest first)
    sorted_jobs = sorted(
        filtered_jobs,
        key=lambda x: x.created_at,
        reverse=True,
    )

    # Apply pagination
    paginated = sorted_jobs[offset:offset + limit]

    return VideoListResponse(
        jobs=[job_to_response(j) for j in paginated],
        total=len(filtered_jobs),
    )


@app.delete("/api/videos/{job_id}")
async def cancel_video_job(job_id: str):
    """Cancel a video generation job.

    Args:
        job_id: Job identifier

    Returns:
        Success status
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status in [VideoJobStatus.COMPLETED, VideoJobStatus.FAILED]:
        raise HTTPException(status_code=400, detail="Job already finished")

    if job.status == VideoJobStatus.CANCELLED:
        raise HTTPException(status_code=400, detail="Job already cancelled")

    # Mark as cancelled
    job.update_status(VideoJobStatus.CANCELLED)
    job.error = "Cancelled by user"

    # Save updated job
    await job_store.save(job)

    logger.info(f"Cancelled video job {job_id}")

    return {"success": True, "message": "Job cancelled"}


# ==================== Static Video Files (Local Development) ====================


@app.get("/videos/{filename}")
async def serve_video(filename: str):
    """Serve video files from local storage.

    This endpoint is only used when GCS is not configured.

    Args:
        filename: Video filename (e.g., vid_123456789.mp4)

    Returns:
        Video file
    """
    video_path = Path(settings.local_video_dir) / filename

    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")

    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=filename,
    )


# ==================== Debug Endpoints ====================


@app.get("/api/videos/{job_id}/details")
async def get_video_job_details(job_id: str):
    """Get full job details including shot plan (debug endpoint).

    Args:
        job_id: Job identifier

    Returns:
        Full job details
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job": job.model_dump(),
        "config": job.config.model_dump(),
    }


@app.get("/api/videos/{job_id}/shots")
async def get_video_job_shots(job_id: str):
    """Get shot-by-shot breakdown for debugging.

    Returns each shot with:
    - Sequence number and page URL
    - Actions (what elements to interact with)
    - Narration text
    - Element details (name, role, CDP info)

    Args:
        job_id: Job identifier

    Returns:
        Shot-by-shot breakdown
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    shots_breakdown = []

    # Get shot plan from debug_info
    shot_plan_data = job.debug_info.get("shot_plan", {}) if job.debug_info else {}
    shots_data = shot_plan_data.get("shots", [])

    # Get narration script
    narration_segments = []
    if job.narration_script:
        if hasattr(job.narration_script, "segments"):
            narration_segments = job.narration_script.segments
        elif isinstance(job.narration_script, dict):
            narration_segments = job.narration_script.get("segments", [])

    # Get site model elements for lookup
    site_model_data = job.debug_info.get("site_model", {}) if job.debug_info else {}
    elements_by_id = {}
    for page in site_model_data.get("pages", []):
        for el in page.get("elements", []):
            elements_by_id[el["id"]] = el

    # Build shot breakdown
    for shot in shots_data:
        # Find matching narration segment
        narration_text = None
        for seg in narration_segments:
            seg_seq = seg.shot_sequence if hasattr(seg, "shot_sequence") else seg.get("shot_sequence")
            if seg_seq == shot.get("sequence"):
                narration_text = seg.text if hasattr(seg, "text") else seg.get("text")
                break

        # Enrich actions with element details
        enriched_actions = []
        for action in shot.get("actions", []):
            element_id = action.get("element_id")
            element_info = elements_by_id.get(element_id, {}) if element_id else {}

            enriched_actions.append({
                "type": action.get("type"),
                "element_id": element_id,
                "value": action.get("value"),
                "element_name": element_info.get("name"),
                "element_role": element_info.get("role"),
            })

        shots_breakdown.append({
            "sequence": shot.get("sequence"),
            "page_url": shot.get("page_url"),
            "description": shot.get("description"),
            "narration": narration_text,
            "actions": enriched_actions,
            "action_count": len(enriched_actions),
        })

    return {
        "job_id": job.id,
        "status": job.status.value,
        "url": job.config.url,
        "goal": job.config.goal,
        "total_shots": len(shots_breakdown),
        "shots": shots_breakdown,
    }


@app.get("/api/videos/{job_id}/shots/{shot_sequence}")
async def get_video_job_shot_detail(job_id: str, shot_sequence: int):
    """Get detailed info for a specific shot.

    Returns:
    - Full element details including locators and CDP info
    - Page elements available on that page
    - Execution result if available

    Args:
        job_id: Job identifier
        shot_sequence: Shot sequence number (1-indexed)

    Returns:
        Detailed shot information
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # Get shot plan
    shot_plan_data = job.debug_info.get("shot_plan", {}) if job.debug_info else {}
    shots_data = shot_plan_data.get("shots", [])

    # Find the specific shot
    shot_data = None
    for s in shots_data:
        if s.get("sequence") == shot_sequence:
            shot_data = s
            break

    if shot_data is None:
        raise HTTPException(status_code=404, detail=f"Shot {shot_sequence} not found")

    # Get site model for element details
    site_model_data = job.debug_info.get("site_model", {}) if job.debug_info else {}

    # Find page elements for this shot's URL
    page_elements = []
    shot_url = shot_data.get("page_url", "")
    for page in site_model_data.get("pages", []):
        if page.get("url") == shot_url or shot_url in page.get("url", ""):
            page_elements = page.get("elements", [])
            break

    # Get narration for this shot
    narration_text = None
    if job.narration_script:
        segments = []
        if hasattr(job.narration_script, "segments"):
            segments = job.narration_script.segments
        elif isinstance(job.narration_script, dict):
            segments = job.narration_script.get("segments", [])

        for seg in segments:
            seg_seq = seg.shot_sequence if hasattr(seg, "shot_sequence") else seg.get("shot_sequence")
            if seg_seq == shot_sequence:
                narration_text = seg.text if hasattr(seg, "text") else seg.get("text")
                break

    # Get execution result if available
    execution_result = None
    if job.shot_list:
        for executed_shot in job.shot_list:
            seq = executed_shot.sequence if hasattr(executed_shot, "sequence") else executed_shot.get("sequence")
            if seq == shot_sequence:
                if hasattr(executed_shot, "model_dump"):
                    execution_result = executed_shot.model_dump()
                else:
                    execution_result = executed_shot
                break

    return {
        "job_id": job.id,
        "shot": {
            "sequence": shot_data.get("sequence"),
            "page_url": shot_data.get("page_url"),
            "description": shot_data.get("description"),
            "actions": shot_data.get("actions", []),
        },
        "narration": narration_text,
        "page_elements": page_elements,
        "page_element_count": len(page_elements),
        "execution_result": execution_result,
    }


# ==================== Server Runner ====================


def run_server():
    """Run the FastAPI server."""
    uvicorn.run(
        "video_generator.api.server:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
