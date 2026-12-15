from PIL import Image, ImageDraw, ImageFont

from .scene import D, W


def face(sz, b=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyh" + ("bd" if b else "") + ".ttc", sz)


def main():
    board = Image.new("RGB", (1856, 1186), "#10212d")
    pen = ImageDraw.Draw(board)
    pen.text((20, 16), "通鼎实验大楼   /   自动建模与半自动建模", font=face(32, True), fill="white")
    pen.text(
        (1830, 29), "DJI_01    ·    同机位对照    /    0307", anchor="ra", font=face(20), fill="#92e1cf"
    )
    for j, (key, t) in enumerate(
        [
            ("new", "01   全自动版     ·     20,738 面"),
            ("prior", "02   上一版     ·     人工辅助，54,498 面"),
            ("photo", "03   航拍照片     ·     去畸变图像"),
            ("slats", "04   自动版近景     ·     格栅、窗框、空调分层"),
        ]
    ):
        im = Image.open(W / ("v_" + key + ".jpg"))
        w, h = im.size
        crop = im.crop((100, 91, 1774, 1012)) if j < 3 else im.crop((0, 58, 1440, 850))
        x = 20 + (j % 2) * 916
        y = 74 + (j // 2) * 549
        board.paste(crop.resize((900, 495), Image.Resampling.LANCZOS), (x, y + 40))
        pen.text((x, y), t, font=face(23, True), fill="#77e4ca" if j in [0, 3] else "#dae4eb")
    board.save(D / "通鼎_同机位对比.jpg", quality=96, subsampling=0)
    board.resize((742, 474)).save(W / "sheet.jpg", quality=95)


if __name__ == "__main__":
    main()
