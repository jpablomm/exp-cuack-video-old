"""Video job models."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class VideoJobStatus(str, Enum):
    """Video job status enum."""

    PENDING = "pending"
    PLANNING = "planning"
    CAPTURING = "capturing"
    OVERLAYING = "overlaying"  # Applying text overlays, titles, etc.
    NARRATING = "narrating"
    SYNTHESIZING = "synthesizing"
    RENDERING = "rendering"
    UPLOADING = "uploading"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class OverlayConfig(BaseModel):
    """Configuration for video overlays."""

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

    # Style overrides (take precedence over extracted brand colors)
    accent_color: str | None = Field(default=None, description="Accent color (e.g., #3B82F6)")
    background_color: str | None = Field(default=None, description="Overlay background color")
    text_color: str | None = Field(default=None, description="Text color")


class VideoJobConfig(BaseModel):
    """Configuration for a video generation job."""

    url: str = Field(..., description="URL of the page to record")
    goal: str = Field(..., description="Description of what to demonstrate")
    voice_id: str = Field(default="alloy", description="TTS voice ID")
    resolution: str = Field(default="1080p", description="Video resolution (720p or 1080p)")
    cookies: list[dict[str, Any]] | None = Field(
        default=None, description="Cookies for authentication"
    )
    max_shots: int = Field(default=20, description="Maximum number of shots")
    max_duration_seconds: int = Field(default=300, description="Maximum video duration (5 min)")

    # Overlay configuration
    overlays: OverlayConfig = Field(
        default_factory=OverlayConfig,
        description="Overlay configuration (intro, outro, step labels, etc.)"
    )


class VideoJob(BaseModel):
    """Video generation job state."""

    id: str = Field(..., description="Unique job identifier")
    config: VideoJobConfig = Field(..., description="Job configuration")
    status: VideoJobStatus = Field(default=VideoJobStatus.PENDING, description="Current status")
    progress: int = Field(default=0, ge=0, le=100, description="Progress percentage")

    # Planning results
    shot_list: list[Any] | None = Field(default=None, description="Planned shots")

    # Narration
    narration_script: Any | None = Field(default=None, description="Generated narration script")
    audio_path: str | None = Field(default=None, description="Path to synthesized audio")

    # Final output
    video_path: str | None = Field(default=None, description="Path to rendered video")
    video_url: str | None = Field(default=None, description="Signed GCS URL")
    duration_seconds: float | None = Field(default=None, description="Final video duration")

    # Metadata
    error: str | None = Field(default=None, description="Error message if failed")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)

    # Processing metadata
    current_step: str | None = Field(default=None, description="Current processing step")
    step_progress: dict[str, Any] | None = Field(default=None, description="Per-step progress")

    # Debug info (stores planning details for debugging)
    debug_info: dict[str, Any] | None = Field(
        default=None,
        description="Debug info including site_model and shot_plan for troubleshooting"
    )

    def update_status(self, status: VideoJobStatus, progress: int | None = None) -> None:
        """Update job status and optionally progress.

        Args:
            status: New status
            progress: New progress percentage
        """
        self.status = status

        if progress is not None:
            self.progress = progress

        if status == VideoJobStatus.PLANNING and not self.started_at:
            self.started_at = datetime.utcnow()

        if status in [VideoJobStatus.COMPLETED, VideoJobStatus.FAILED, VideoJobStatus.CANCELLED]:
            self.completed_at = datetime.utcnow()

    def fail(self, error: str) -> None:
        """Mark job as failed with error message.

        Args:
            error: Error message
        """
        self.error = error
        self.update_status(VideoJobStatus.FAILED)

    def complete(self, video_url: str, duration_seconds: float) -> None:
        """Mark job as completed with results.

        Args:
            video_url: Signed GCS URL to final video
            duration_seconds: Video duration
        """
        self.video_url = video_url
        self.duration_seconds = duration_seconds
        self.update_status(VideoJobStatus.COMPLETED, progress=100)
