"""Overlay models for visual enhancements on video frames."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class OverlayType(str, Enum):
    """Types of overlays that can be applied to video frames."""

    TITLE_CARD = "title_card"  # Full-screen intro slide
    STEP_LABEL = "step_label"  # "Step 1: Click Settings"
    LOWER_THIRD = "lower_third"  # Bottom info bar
    SIDE_PANEL = "side_panel"  # Split-screen with text
    CAPTION = "caption"  # Subtitle-style text
    CALLOUT = "callout"  # Arrow pointing to element
    OUTRO_CARD = "outro_card"  # Full-screen ending slide
    PROGRESS_BAR = "progress_bar"  # Video progress indicator


class OverlayPosition(str, Enum):
    """Position of overlay on frame."""

    TOP_LEFT = "top_left"
    TOP_CENTER = "top_center"
    TOP_RIGHT = "top_right"
    CENTER = "center"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_CENTER = "bottom_center"
    BOTTOM_RIGHT = "bottom_right"
    LEFT_PANEL = "left_panel"  # 30% left side panel
    RIGHT_PANEL = "right_panel"  # 30% right side panel
    FULL_SCREEN = "full_screen"  # Covers entire frame


class OverlayStyle(BaseModel):
    """Styling options for overlays."""

    background_color: str = Field(
        default="rgba(0, 0, 0, 0.85)",
        description="Background color (CSS format)",
    )
    text_color: str = Field(
        default="#FFFFFF",
        description="Primary text color",
    )
    accent_color: str = Field(
        default="#3B82F6",
        description="Accent color for highlights, borders",
    )
    font_family: str = Field(
        default="Inter, system-ui, sans-serif",
        description="Font family stack",
    )
    title_size: int = Field(
        default=72,
        description="Title font size in pixels",
    )
    subtitle_size: int = Field(
        default=32,
        description="Subtitle font size in pixels",
    )
    body_size: int = Field(
        default=24,
        description="Body text font size in pixels",
    )
    padding: int = Field(
        default=20,
        description="Padding in pixels",
    )
    border_radius: int = Field(
        default=8,
        description="Border radius in pixels",
    )
    logo_url: str | None = Field(
        default=None,
        description="URL of logo image to display on title/outro cards",
    )

    def to_css_vars(self) -> dict[str, Any]:
        """Convert style to CSS variable dict for templates."""
        return {
            "background_color": self.background_color,
            "text_color": self.text_color,
            "accent_color": self.accent_color,
            "font_family": self.font_family,
            "title_size": self.title_size,
            "subtitle_size": self.subtitle_size,
            "body_size": self.body_size,
            "padding": self.padding,
            "border_radius": self.border_radius,
            "logo_url": self.logo_url,
        }


class Overlay(BaseModel):
    """A single overlay to apply to video frames."""

    type: OverlayType = Field(..., description="Type of overlay")
    position: OverlayPosition = Field(
        default=OverlayPosition.BOTTOM_CENTER,
        description="Position on frame",
    )

    # Content fields
    title: str | None = Field(default=None, description="Main title text")
    subtitle: str | None = Field(default=None, description="Secondary text")
    body: str | None = Field(default=None, description="Body text content")
    step_number: int | None = Field(default=None, description="Step number for step labels")
    bullets: list[str] | None = Field(default=None, description="Bullet points for panels")

    # Timing (which frames to apply to)
    start_frame: int = Field(
        default=0,
        description="First frame to show overlay",
    )
    end_frame: int | None = Field(
        default=None,
        description="Last frame to show overlay (None = end of shot)",
    )
    fade_in_frames: int = Field(
        default=5,
        description="Number of frames for fade-in animation",
    )
    fade_out_frames: int = Field(
        default=5,
        description="Number of frames for fade-out animation",
    )

    # Styling
    style: OverlayStyle = Field(
        default_factory=OverlayStyle,
        description="Visual style options",
    )

    # For callouts - element to point to
    target_selector: str | None = Field(
        default=None,
        description="CSS selector for callout target",
    )
    target_position: dict[str, int] | None = Field(
        default=None,
        description="Target position {x, y, width, height} for callout",
    )


class ShotOverlays(BaseModel):
    """Overlays configuration for a single shot."""

    shot_sequence: int = Field(..., description="Shot sequence number")
    overlays: list[Overlay] = Field(
        default_factory=list,
        description="List of overlays to apply",
    )


class VideoOverlayConfig(BaseModel):
    """User-provided overlay configuration options."""

    # DEPRECATED: Static intro/outro cards are replaced by logo animation
    enable_intro: bool = Field(default=False, description="DEPRECATED: Use logo animation instead")
    enable_outro: bool = Field(default=False, description="DEPRECATED: Use logo watermark instead")
    enable_step_labels: bool = Field(default=True, description="Show step number labels")
    enable_progress_bar: bool = Field(default=False, description="Show progress bar")
    enable_captions: bool = Field(default=False, description="Show captions from narration")

    # Custom content
    custom_intro_title: str | None = Field(default=None, description="Custom intro title")
    custom_intro_subtitle: str | None = Field(default=None, description="Custom intro subtitle")
    custom_outro_title: str | None = Field(default=None, description="Custom outro title")
    custom_outro_subtitle: str | None = Field(default=None, description="Custom outro subtitle")

    # Style overrides
    style: OverlayStyle | None = Field(default=None, description="Style overrides")


class VideoOverlays(BaseModel):
    """Complete overlay configuration for a video."""

    job_id: str = Field(..., description="Associated job ID")

    # Full-screen cards
    intro: Overlay | None = Field(default=None, description="Intro title card")
    outro: Overlay | None = Field(default=None, description="Outro card")

    # Per-shot overlays
    shot_overlays: list[ShotOverlays] = Field(
        default_factory=list,
        description="Overlays for each shot",
    )

    # Global flags
    show_progress_bar: bool = Field(default=False, description="Show progress bar")
    show_step_numbers: bool = Field(default=True, description="Auto-generate step labels")

    # Default style
    default_style: OverlayStyle = Field(
        default_factory=OverlayStyle,
        description="Default style for all overlays",
    )

    @classmethod
    def from_config(
        cls,
        job_id: str,
        config: VideoOverlayConfig,
        goal: str,
        url: str,
    ) -> "VideoOverlays":
        """Create VideoOverlays from user config.

        Args:
            job_id: Job ID
            config: User-provided overlay config
            goal: Video goal/description
            url: Target URL

        Returns:
            Configured VideoOverlays instance
        """
        intro = None
        outro = None
        default_style = config.style or OverlayStyle()

        if config.enable_intro:
            intro = Overlay(
                type=OverlayType.TITLE_CARD,
                position=OverlayPosition.FULL_SCREEN,
                title=config.custom_intro_title or f"Demo: {goal}",
                subtitle=config.custom_intro_subtitle or url,
                style=default_style,
            )

        if config.enable_outro:
            outro = Overlay(
                type=OverlayType.OUTRO_CARD,
                position=OverlayPosition.FULL_SCREEN,
                title=config.custom_outro_title or "Thanks for watching!",
                subtitle=config.custom_outro_subtitle or "Generated with Neatix Video",
                style=default_style,
            )

        return cls(
            job_id=job_id,
            intro=intro,
            outro=outro,
            show_progress_bar=config.enable_progress_bar,
            show_step_numbers=config.enable_step_labels,
            default_style=default_style,
        )
