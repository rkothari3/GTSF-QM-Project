from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


def add_text(slide, text, left, top, width, height, size, bold=False,
             color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def build_slide(hit_rate, avg_days, adf_pvalue, out_path="XLK_Basket_Slide.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg_fill = slide.background.fill
    bg_fill.solid()
    bg_fill.fore_color.rgb = RGBColor(0x0D, 0x1B, 0x2A)

    add_text(
        slide,
        "XLK vs. Synthetic Basket: Is the Spread Exploitable?",
        0.4,
        0.2,
        12.5,
        0.9,
        size=28,
        bold=True,
        color=RGBColor(0xFF, 0xD7, 0x00),
        align=PP_ALIGN.CENTER,
    )

    slide.shapes.add_picture("figures/plot3_zscore.png", Inches(0.4), Inches(1.2), Inches(8.5), Inches(4.5))

    statbox_left = 9.2
    add_text(slide, "KEY FINDINGS", statbox_left, 1.2, 3.8, 0.5, size=13, bold=True,
             color=RGBColor(0xFF, 0xD7, 0x00))

    add_text(slide, f"Hit Rate\n{hit_rate}%", statbox_left, 1.9, 3.8, 1.0, size=26, bold=True,
             color=RGBColor(0x00, 0xFF, 0x88), align=PP_ALIGN.CENTER)

    add_text(slide, f"Avg Reversion\n{avg_days} days", statbox_left, 3.1, 3.8, 1.0, size=26, bold=True,
             color=RGBColor(0x00, 0xCC, 0xFF), align=PP_ALIGN.CENTER)

    adf_text = (
        f"ADF p-value: {adf_pvalue:.4f}\n(spread is stationary)"
        if adf_pvalue < 0.05
        else f"ADF p-value: {adf_pvalue:.4f}\n(spread NOT stationary)"
    )
    add_text(slide, adf_text, statbox_left, 4.3, 3.8, 0.8, size=12,
             color=RGBColor(0xCC, 0xCC, 0xCC))

    if adf_pvalue < 0.05:
        conclusion = (
            "The XLK-synthetic spread appears stationary and mean-reverting in this sample, "
            f"with a {hit_rate}% hit rate, though static weights and basis risk still matter."
        )
    else:
        conclusion = (
            "Signals show episodic reversion, but ADF does not confirm full-sample stationarity; "
            "treat this as conditional alpha with meaningful basis risk."
        )
    add_text(slide, conclusion, 0.4, 6.8, 12.5, 0.6, size=11,
             color=RGBColor(0xAA, 0xAA, 0xAA), align=PP_ALIGN.CENTER)

    prs.save(out_path)
    print(f"Slide saved -> {out_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4:
        raise SystemExit("Usage: python build_slide.py <HIT_RATE> <AVG_DAYS> <ADF_PVALUE>")

    hit_rate_arg = float(sys.argv[1])
    avg_days_arg = float(sys.argv[2])
    adf_pvalue_arg = float(sys.argv[3])
    build_slide(hit_rate_arg, avg_days_arg, adf_pvalue_arg)
