"""Logo animation service.

Generates animated logo reveals and watermarks without external dependencies.
Uses PIL for frame generation - produces frame sequences for video assembly.
"""

import logging
import math
import tempfile
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

from video_generator.config import get_settings
from video_generator.models.shot import Shot, CapturedFrame

logger = logging.getLogger(__name__)
settings = get_settings()


class LogoAnimationService:
    """Generates animated logo sequences for video intros and watermarks."""

    def __init__(self, output_dir: Path | None = None):
        """Initialize logo animation service.

        Args:
            output_dir: Directory for generated frames. Creates temp dir if None.
        """
        if output_dir:
            self.output_dir = output_dir
        else:
            self.output_dir = Path(tempfile.mkdtemp(prefix="logo_anim_"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def create_logo_intro(
        self,
        logo_url: str | None,
        accent_color: str = "#3B82F6",
        duration_ms: int | None = None,
    ) -> Shot | None:
        """Create an animated logo intro shot.

        Animation sequence:
        1. Fade in from black (0-40% of duration)
        2. Hold with subtle glow pulse (40-80% of duration)
        3. Fade out to first frame of demo (80-100% of duration)

        Args:
            logo_url: URL or path to logo image. If None, returns None.
            accent_color: Brand accent color for glow effect.
            duration_ms: Animation duration. Defaults to settings.

        Returns:
            Shot with animated frames, or None if no logo.
        """
        if not logo_url:
            logger.info("No logo URL provided, skipping logo intro")
            return None

        duration_ms = duration_ms or settings.logo_animation_duration_ms
        fps = settings.video_fps
        total_frames = int(duration_ms / 1000 * fps)

        logger.info(f"Creating logo intro animation: {total_frames} frames, {duration_ms}ms")

        try:
            # Load logo image
            logo = await self._load_logo(logo_url)
            if logo is None:
                return None

            # Generate animation frames
            frames = await self._generate_intro_frames(
                logo=logo,
                accent_color=accent_color,
                total_frames=total_frames,
            )

            # Create shot
            intro_dir = self.output_dir / "logo_intro"
            intro_dir.mkdir(exist_ok=True)

            captured_frames = []
            for i, frame_img in enumerate(frames):
                frame_path = intro_dir / f"frame_{i:05d}.png"
                frame_img.save(frame_path, "PNG")

                captured_frames.append(
                    CapturedFrame(
                        shot_sequence=0,
                        frame_number=i,
                        image_path=str(frame_path),
                        timestamp_ms=int(i * (1000 / fps)),
                        viewport_width=settings.video_width,
                        viewport_height=settings.video_height,
                    )
                )

            shot = Shot(
                sequence=0,
                description="Logo Intro",
                url="",
                duration_ms=duration_ms,
                frames=captured_frames,
                is_captured=True,
                capture_completed_at=datetime.utcnow(),
            )

            logger.info(f"Logo intro created: {len(frames)} frames")
            return shot

        except Exception as e:
            logger.error(f"Failed to create logo intro: {e}")
            return None

    async def apply_logo_watermark(
        self,
        shots: list[Shot],
        logo_url: str | None,
        duration_ms: int | None = None,
        opacity: float | None = None,
    ) -> list[Shot]:
        """Apply a small logo watermark to the final frames.

        The watermark fades in during the last N seconds of the video,
        positioned in the bottom-right corner.

        Args:
            shots: List of shots to modify.
            logo_url: URL or path to logo image.
            duration_ms: How long to show watermark. Defaults to settings.
            opacity: Watermark opacity (0.0-1.0). Defaults to settings.

        Returns:
            Modified shots with watermark applied.
        """
        if not logo_url or not shots:
            return shots

        duration_ms = duration_ms or settings.logo_watermark_duration_ms
        opacity = opacity or settings.logo_watermark_opacity
        fps = settings.video_fps
        watermark_frames = int(duration_ms / 1000 * fps)

        try:
            # Load and prepare watermark
            logo = await self._load_logo(logo_url)
            if logo is None:
                return shots

            watermark = self._prepare_watermark(logo, opacity)

            # Calculate total frames and find where to start
            total_frames = sum(len(s.frames) for s in shots)
            start_frame = max(0, total_frames - watermark_frames)

            logger.info(
                f"Applying watermark to last {watermark_frames} frames "
                f"(starting at frame {start_frame})"
            )

            # Apply watermark to frames
            current_frame = 0
            frames_modified = 0

            for shot in shots:
                for frame in shot.frames:
                    if current_frame >= start_frame:
                        # Calculate fade-in progress (0.0 to 1.0)
                        progress = (current_frame - start_frame) / watermark_frames
                        fade_opacity = min(1.0, progress * 2)  # Fade in over first half

                        self._apply_watermark_to_frame(
                            frame.image_path,
                            watermark,
                            fade_opacity,
                        )
                        frames_modified += 1

                    current_frame += 1

            logger.info(f"Watermark applied to {frames_modified} frames")
            return shots

        except Exception as e:
            logger.warning(f"Failed to apply watermark: {e}")
            return shots

    async def _load_logo(self, logo_url: str) -> Image.Image | None:
        """Load logo from URL or local path.

        Args:
            logo_url: URL or file path to logo.

        Returns:
            PIL Image or None if loading fails.
        """
        try:
            if logo_url.startswith("data:"):
                # Handle data URL
                import base64
                from io import BytesIO

                # Extract base64 data
                header, data = logo_url.split(",", 1)
                image_data = base64.b64decode(data)
                return Image.open(BytesIO(image_data)).convert("RGBA")

            elif logo_url.startswith(("http://", "https://")):
                # Fetch from URL
                import httpx

                async with httpx.AsyncClient() as client:
                    response = await client.get(logo_url, timeout=10.0)
                    response.raise_for_status()

                    from io import BytesIO
                    return Image.open(BytesIO(response.content)).convert("RGBA")

            else:
                # Local file path
                return Image.open(logo_url).convert("RGBA")

        except Exception as e:
            logger.error(f"Failed to load logo from {logo_url[:50]}...: {e}")
            return None

    async def _generate_intro_frames(
        self,
        logo: Image.Image,
        accent_color: str,
        total_frames: int,
    ) -> list[Image.Image]:
        """Generate frames for logo intro animation.

        Animation phases:
        - 0-40%: Fade in + scale up from 0.8x to 1.0x
        - 40-80%: Hold with subtle glow pulse
        - 80-100%: Fade out

        Args:
            logo: Logo image (RGBA).
            accent_color: Color for glow effect.
            total_frames: Number of frames to generate.

        Returns:
            List of frame images.
        """
        width = settings.video_width
        height = settings.video_height

        # Resize logo to fit nicely (max 25% of screen width)
        max_logo_width = int(width * 0.25)
        max_logo_height = int(height * 0.20)
        logo = self._resize_logo(logo, max_logo_width, max_logo_height)

        # Parse accent color for glow
        glow_color = self._parse_color(accent_color)

        frames = []
        for i in range(total_frames):
            progress = i / max(1, total_frames - 1)

            # Calculate animation parameters
            if progress < 0.4:
                # Phase 1: Fade in + scale up
                phase_progress = progress / 0.4
                opacity = self._ease_out_cubic(phase_progress)
                scale = 0.85 + 0.15 * self._ease_out_cubic(phase_progress)
                glow_intensity = phase_progress * 0.5
            elif progress < 0.8:
                # Phase 2: Hold with subtle pulse
                phase_progress = (progress - 0.4) / 0.4
                opacity = 1.0
                scale = 1.0
                # Subtle pulse effect
                glow_intensity = 0.5 + 0.15 * math.sin(phase_progress * math.pi * 2)
            else:
                # Phase 3: Fade out
                phase_progress = (progress - 0.8) / 0.2
                opacity = 1.0 - self._ease_in_cubic(phase_progress)
                scale = 1.0
                glow_intensity = 0.5 * (1.0 - phase_progress)

            # Create frame
            frame = self._create_intro_frame(
                logo=logo,
                width=width,
                height=height,
                opacity=opacity,
                scale=scale,
                glow_color=glow_color,
                glow_intensity=glow_intensity,
            )
            frames.append(frame)

        return frames

    def _create_intro_frame(
        self,
        logo: Image.Image,
        width: int,
        height: int,
        opacity: float,
        scale: float,
        glow_color: tuple[int, int, int],
        glow_intensity: float,
    ) -> Image.Image:
        """Create a single intro frame.

        Args:
            logo: Logo image.
            width: Frame width.
            height: Frame height.
            opacity: Logo opacity (0.0-1.0).
            scale: Logo scale factor.
            glow_color: RGB color for glow.
            glow_intensity: Glow strength (0.0-1.0).

        Returns:
            Frame image (RGB).
        """
        # Create dark gradient background
        frame = self._create_gradient_background(width, height, glow_color, glow_intensity)

        # Scale logo
        if scale != 1.0:
            new_size = (int(logo.width * scale), int(logo.height * scale))
            scaled_logo = logo.resize(new_size, Image.Resampling.LANCZOS)
        else:
            scaled_logo = logo

        # Apply opacity
        if opacity < 1.0:
            # Adjust alpha channel
            r, g, b, a = scaled_logo.split()
            a = a.point(lambda x: int(x * opacity))
            scaled_logo = Image.merge("RGBA", (r, g, b, a))

        # Add glow effect behind logo
        if glow_intensity > 0:
            glow = self._create_glow(scaled_logo, glow_color, glow_intensity)
            glow_x = (width - glow.width) // 2
            glow_y = (height - glow.height) // 2
            frame.paste(glow, (glow_x, glow_y), glow)

        # Center logo on frame
        logo_x = (width - scaled_logo.width) // 2
        logo_y = (height - scaled_logo.height) // 2
        frame.paste(scaled_logo, (logo_x, logo_y), scaled_logo)

        return frame.convert("RGB")

    def _create_gradient_background(
        self,
        width: int,
        height: int,
        accent_color: tuple[int, int, int],
        intensity: float,
    ) -> Image.Image:
        """Create a dark gradient background with subtle accent color.

        Args:
            width: Image width.
            height: Image height.
            accent_color: RGB accent color.
            intensity: How much accent color to blend in.

        Returns:
            RGBA background image.
        """
        # Base dark gradient
        base = Image.new("RGBA", (width, height))
        draw = ImageDraw.Draw(base)

        # Radial gradient from center
        center_x, center_y = width // 2, height // 2
        max_dist = math.sqrt(center_x**2 + center_y**2)

        for y in range(height):
            for x in range(0, width, 4):  # Sample every 4px for speed
                dist = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                ratio = dist / max_dist

                # Dark center, darker edges
                base_brightness = int(25 - 15 * ratio)

                # Blend in accent color
                r = int(base_brightness + accent_color[0] * intensity * 0.1 * (1 - ratio))
                g = int(base_brightness + accent_color[1] * intensity * 0.1 * (1 - ratio))
                b = int(base_brightness + accent_color[2] * intensity * 0.1 * (1 - ratio))

                # Draw a small rectangle for speed
                draw.rectangle([x, y, x + 3, y], fill=(r, g, b, 255))

        return base

    def _create_glow(
        self,
        logo: Image.Image,
        color: tuple[int, int, int],
        intensity: float,
    ) -> Image.Image:
        """Create a glow effect for the logo.

        Args:
            logo: Logo image.
            color: Glow color RGB.
            intensity: Glow strength (0.0-1.0).

        Returns:
            Glow image (RGBA).
        """
        # Create larger canvas for glow
        padding = 60
        glow_size = (logo.width + padding * 2, logo.height + padding * 2)
        glow = Image.new("RGBA", glow_size, (0, 0, 0, 0))

        # Create solid color version of logo shape
        r, g, b, a = logo.split()
        colored = Image.new("RGBA", logo.size, (*color, 255))
        colored.putalpha(a)

        # Paste centered
        glow.paste(colored, (padding, padding), colored)

        # Apply heavy blur
        glow = glow.filter(ImageFilter.GaussianBlur(radius=30))

        # Adjust intensity
        if intensity < 1.0:
            r, g, b, a = glow.split()
            a = a.point(lambda x: int(x * intensity))
            glow = Image.merge("RGBA", (r, g, b, a))

        return glow

    def _prepare_watermark(
        self,
        logo: Image.Image,
        opacity: float,
    ) -> Image.Image:
        """Prepare watermark version of logo.

        Args:
            logo: Original logo image.
            opacity: Target opacity.

        Returns:
            Small, semi-transparent logo for watermark.
        """
        # Resize to small watermark size (max 100px wide)
        max_size = 100
        ratio = min(max_size / logo.width, max_size / logo.height)
        new_size = (int(logo.width * ratio), int(logo.height * ratio))
        watermark = logo.resize(new_size, Image.Resampling.LANCZOS)

        # Apply opacity
        r, g, b, a = watermark.split()
        a = a.point(lambda x: int(x * opacity))
        watermark = Image.merge("RGBA", (r, g, b, a))

        return watermark

    def _apply_watermark_to_frame(
        self,
        frame_path: str,
        watermark: Image.Image,
        fade_opacity: float,
    ) -> None:
        """Apply watermark to a frame file.

        Args:
            frame_path: Path to frame image.
            watermark: Watermark image (RGBA).
            fade_opacity: Additional fade opacity (0.0-1.0).
        """
        frame = Image.open(frame_path).convert("RGBA")

        # Adjust watermark opacity for fade
        if fade_opacity < 1.0:
            r, g, b, a = watermark.split()
            a = a.point(lambda x: int(x * fade_opacity))
            faded_watermark = Image.merge("RGBA", (r, g, b, a))
        else:
            faded_watermark = watermark

        # Position in bottom-right corner with padding
        padding = 20
        x = frame.width - faded_watermark.width - padding
        y = frame.height - faded_watermark.height - padding

        # Composite
        frame.paste(faded_watermark, (x, y), faded_watermark)

        # Save back as RGB
        frame.convert("RGB").save(frame_path)

    def _resize_logo(
        self,
        logo: Image.Image,
        max_width: int,
        max_height: int,
    ) -> Image.Image:
        """Resize logo to fit within bounds while maintaining aspect ratio.

        Args:
            logo: Logo image.
            max_width: Maximum width.
            max_height: Maximum height.

        Returns:
            Resized logo.
        """
        ratio = min(max_width / logo.width, max_height / logo.height)
        if ratio < 1.0:
            new_size = (int(logo.width * ratio), int(logo.height * ratio))
            return logo.resize(new_size, Image.Resampling.LANCZOS)
        return logo

    def _parse_color(self, hex_color: str) -> tuple[int, int, int]:
        """Parse hex color to RGB tuple.

        Args:
            hex_color: Hex color string (e.g., '#3B82F6').

        Returns:
            RGB tuple.
        """
        hex_color = hex_color.lstrip("#")
        if len(hex_color) == 3:
            hex_color = "".join(c * 2 for c in hex_color)
        return (
            int(hex_color[0:2], 16),
            int(hex_color[2:4], 16),
            int(hex_color[4:6], 16),
        )

    def _ease_out_cubic(self, t: float) -> float:
        """Cubic ease-out function for smooth animation."""
        return 1 - pow(1 - t, 3)

    def _ease_in_cubic(self, t: float) -> float:
        """Cubic ease-in function for smooth animation."""
        return t * t * t


# Global service instance
_logo_animation_service: LogoAnimationService | None = None


async def get_logo_animation_service() -> LogoAnimationService:
    """Get or create the global logo animation service instance."""
    global _logo_animation_service
    if _logo_animation_service is None:
        _logo_animation_service = LogoAnimationService()
    return _logo_animation_service
