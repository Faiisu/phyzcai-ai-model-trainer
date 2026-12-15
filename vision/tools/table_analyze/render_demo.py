"""Thin demo renderer for dining table analysis (pure consumer of results.json).

Reads the backend Contract 2 output (`results.json`), the camera ROI config (`tables.json`),
and the source video/frames, and renders an annotated demo MP4 with zero detection or state logic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from table_analyze.schema import load_roi_config
from table_analyze.video import VideoWriter, iter_video_frames, probe_video

STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "FREE_CLEAN": (46, 204, 113),   # Green
    "OCCUPIED": (52, 152, 219),     # Blue
    "FREE_DIRTY": (231, 76, 60),    # Red
}
STATE_LABELS: dict[str, str] = {
    "FREE_CLEAN": "FREE (CLEAN)",
    "OCCUPIED": "OCCUPIED",
    "FREE_DIRTY": "DIRTY (CLEAR)",
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_demo_video(
    video_source: str | Path,
    roi_config_path: str | Path,
    results_path: str | Path,
    out_video: str | Path,
    out_width: int = 1920,
) -> Path:
    roi_cfg = load_roi_config(roi_config_path)
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    meta = probe_video(video_source)

    out_height = int(round(out_width * meta.height / meta.width))
    # Ensure even dimensions for H.264 yuv420p
    out_width -= out_width % 2
    out_height -= out_height % 2

    frames_by_idx = {int(f["frame_idx"]): f for f in results["frames"]}
    font_title = _load_font(24)
    font_hud = _load_font(18)
    font_badge = _load_font(16)
    font_small = _load_font(13)

    last_frame_data = results["frames"][0] if results["frames"] else None

    with VideoWriter(out_video, width=out_width, height=out_height, fps=meta.fps) as writer:
        for frame_idx, t_s, frame_img in iter_video_frames(video_source):
            fdata = frames_by_idx.get(frame_idx, last_frame_data)
            if fdata is None:
                continue
            last_frame_data = fdata

            base = frame_img.resize((out_width, out_height), Image.BILINEAR).convert("RGBA")
            overlay = Image.new("RGBA", (out_width, out_height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # 1. Draw table polygons and status badges
            tables_state = fdata["tables"]
            free_clean_n = 0
            free_dirty_n = 0
            occupied_n = 0
            total_diners = 0
            total_turnovers = 0

            for table in roi_cfg.tables:
                tid = table.table_id
                st = tables_state[tid]
                state_name = st["state"]
                r, g, b = STATE_COLORS.get(state_name, (200, 200, 200))

                if state_name == "FREE_CLEAN":
                    free_clean_n += 1
                elif state_name == "FREE_DIRTY":
                    free_dirty_n += 1
                else:
                    occupied_n += 1
                total_diners += int(st["people_count"])
                total_turnovers += int(st["turnovers"])

                seat_pts = [(x * out_width, y * out_height) for x, y in table.seating_polygon]
                top_pts = [(x * out_width, y * out_height) for x, y in table.tabletop_polygon]

                draw.polygon(seat_pts, outline=(r, g, b, 140), fill=(r, g, b, 24), width=2)
                draw.polygon(top_pts, outline=(r, g, b, 255), fill=(r, g, b, 68), width=4)

                # Draw detected tableware boxes on unoccupied dirty tables
                if not st["occupied"]:
                    for item in st.get("tableware_items", []):
                        bx1, by1, bx2, by2 = item["bbox"]
                        draw.rectangle(
                            [bx1 * out_width, by1 * out_height, bx2 * out_width, by2 * out_height],
                            outline=(255, 220, 60, 230),
                            width=2,
                        )

                # Badge centered on tabletop
                cx = sum(p[0] for p in top_pts) / len(top_pts)
                cy = sum(p[1] for p in top_pts) / len(top_pts)
                if state_name == "OCCUPIED":
                    line1 = f"{tid} | {st['people_count']}p"
                    line2 = "OCCUPIED"
                elif state_name == "FREE_DIRTY":
                    line1 = f"{tid} | DIRTY"
                    line2 = f"items:{st['tableware_count']}"
                else:
                    line1 = f"{tid} | FREE"
                    line2 = "CLEAN"

                bw, bh = 136, 44
                bx = max(4, min(out_width - bw - 4, cx - bw / 2))
                by = max(4, min(out_height - bh - 4, cy - bh / 2))
                draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=6, fill=(15, 20, 28, 215), outline=(r, g, b, 255), width=2)
                draw.text((bx + 8, by + 4), line1, fill=(255, 255, 255, 255), font=font_badge)
                draw.text((bx + 8, by + 24), line2, fill=(r, g, b, 255), font=font_small)

            # 2. Draw tracked person boxes
            for p in fdata["persons"]:
                x1, y1, x2, y2 = p["bbox"]
                px1, py1, px2, py2 = x1 * out_width, y1 * out_height, x2 * out_width, y2 * out_height
                if p["seated"]:
                    col = (46, 204, 113, 230)
                    tag = f"#{p['track_id']} {p['table_id']}"
                else:
                    col = (241, 196, 15, 210)
                    tag = f"#{p['track_id']} walk"
                draw.rectangle([px1, py1, px2, py2], outline=col, width=2)
                draw.rectangle([px1, max(0, py1 - 18), px1 + 78, py1], fill=(15, 20, 28, 190))
                draw.text((px1 + 4, max(0, py1 - 16)), tag, fill=col, font=font_small)

            # 3. Top-left HUD summary panel
            hud_w, hud_h = 440, 260
            draw.rounded_rectangle([18, 18, 18 + hud_w, 18 + hud_h], radius=10, fill=(12, 16, 24, 215), outline=(90, 110, 140, 220), width=2)
            draw.text((34, 30), "DINING TABLE ANALYZER", fill=(255, 255, 255, 255), font=font_title)
            draw.text((34, 62), f"Camera: {roi_cfg.camera_id}  |  {t_s:05.2f}s (f{frame_idx})", fill=(180, 195, 215, 255), font=font_small)
            draw.line([(34, 84), (18 + hud_w - 16, 84)], fill=(70, 85, 110, 200), width=1)

            draw.text((34, 94), f"Occupied tables:   {occupied_n} / {len(roi_cfg.tables)}", fill=(52, 152, 219, 255), font=font_hud)
            draw.text((34, 120), f"Free & Dirty:      {free_dirty_n}", fill=(231, 76, 60, 255), font=font_hud)
            draw.text((34, 146), f"Free & Clean:      {free_clean_n}", fill=(46, 204, 113, 255), font=font_hud)
            draw.text((34, 172), f"Seated diners:     {total_diners}", fill=(255, 255, 255, 255), font=font_hud)
            draw.text((34, 198), f"Total turnovers:   {total_turnovers}", fill=(241, 196, 15, 255), font=font_hud)
            draw.text((34, 232), "Model: RF-DETR Small ONNX (Apache-2.0)", fill=(150, 165, 185, 255), font=font_small)

            out_frame = Image.alpha_composite(base, overlay).convert("RGB")
            writer.write(out_frame)

    return Path(out_video)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render annotated demo MP4 from table_analyze results.json.")
    ap.add_argument("--video", required=True, help="Source video or frame directory")
    ap.add_argument("--config", required=True, help="Camera ROI config JSON")
    ap.add_argument("--results", required=True, help="Backend results.json")
    ap.add_argument("--out", required=True, help="Output demo MP4 path")
    ap.add_argument("--width", type=int, default=1920, help="Output video width (default 1920)")
    args = ap.parse_args(argv)

    out = render_demo_video(args.video, args.config, args.results, args.out, out_width=args.width)
    print(f"Rendered demo video -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
