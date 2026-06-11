"""Create a simple free-to-use black and white workshop image."""

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    output = Path("data/example_shape.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (320, 220), 255)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((45, 60, 275, 175), radius=50, fill=0)
    draw.ellipse((65, 25, 145, 105), fill=0)
    draw.ellipse((175, 25, 255, 105), fill=0)
    draw.polygon(((135, 110), (185, 110), (160, 205)), fill=0)
    image.save(output)
    print(output)


if __name__ == "__main__":
    main()

