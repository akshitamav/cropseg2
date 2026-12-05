# Sketch: signatures only, no bodies. Nothing imports this file yet
# mypy: disable-error-code="empty-body"
import os
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import ClassVar, Optional, Self
from PIL import Image as PILImage
from collections.abc import Callable
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

Box = tuple[int, int, int, int] # x1, y1, x2, y2 in pixels


class ImageModality(Enum):
    Optical = auto()
    SAR = auto()

class Pixel:
    # this is a bit weird to define across everything, but we can
    # probably capture a pixel as all the axes?

    class Channel:
        channel_name: str
        min_value: int
        max_value: int
        value: int

        def __init__(self, channel_name: str, min_value: int, max_value: int, value: int):
            self.channel_name = channel_name
            self.min_value = min_value
            self.max_value = max_value
            self.value = value

    channels: list[Channel]

    def __init__(self, channels: list[Channel]):
        self.channels = channels

class Image:
    path: Optional[Path] # only present if this was read from some location
    image_format: str
    modality: ImageModality
    dimensions: tuple[int, int]

    _FORMATS: ClassVar[dict[str, str]] = {
        "png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF", "tiff": "TIFF",
    }

    def __init__(self, pixels: PILImage.Image, modality: ImageModality,
                 path: Optional[Path] = None, image_format: str = "png"):
        self._pixels = pixels
        self.modality = modality
        self.path = path
        self.image_format = image_format
        self.dimensions = pixels.size

    def pixels(
        self,
    ) -> PILImage.Image:
        return self._pixels

    def pixel(
        self,
        location: tuple[int, int]
    ) -> Pixel:
        value = self._pixels.getpixel(location)
        bands = self._pixels.getbands()
        values = value if isinstance(value, tuple) else (value,)
        channels = [
            Pixel.Channel(name, 0, 255, int(v))
            for name, v in zip(bands, values)
        ]
        return Pixel(channels)

    @property
    def size(
        self,
    ) -> tuple[int, int]:
        return self._pixels.size

    # write this image to the given location
    # with the given format in (png, jpg, tiff)
    def write_to(self, location: Path, image_format: str) -> None:
        fmt = self._FORMATS.get(image_format.lower())
        if fmt is None:
            raise ValueError(f"unsupported image format: {image_format}")
        location = Path(location)
        location.parent.mkdir(parents=True, exist_ok=True)
        img = self._pixels
        if fmt == "JPEG" and img.mode not in ("RGB", "L", "CMYK"):
            img = img.convert("RGB")
        img.save(location, format=fmt)

    @staticmethod
    def load_from(location: Path, image_format: str, modality: ImageModality) -> Image:
        fmt = Image._FORMATS.get(image_format.lower())
        if fmt is None:
            raise ValueError(f"unsupported image format: {image_format}")
        location = Path(location)
        with PILImage.open(location) as opened:
            pixels = opened.copy()
        return Image(pixels, modality, path=location, image_format=image_format.lower())

    def to_mask(self) -> Mask:
        return Mask(self._pixels.convert("L"), self.modality, self.path, self.image_format)

class Mask(Image):
    def to_mask(self) -> Mask:
        return self


@dataclass
class View:
    image: Image
    dimensions: Box

    # take the bounding area specified by `dimensions` and create a new Image
    # from the contents of self.image at those coordinates
    def to_image(self) -> Image:
        ...

    # take the provided image, scale it to fit the area described by `dimensions`,
    # and create a new Image that has it pasted in at that location
    def write_from(self, image: Image) -> Image:
        ...

@dataclass
class Model:
    # OpenRouter model slug: "deepseek/deepseek-v4.1-flash-1017" for the Orchestrator,
    # "black-forest-labs/flux-3-image-klein" for the Generator
    model: str
    # every OpenRouter model lives under this host; each role appends its own endpoint
    base_url: str = "https://openrouter.ai/api/v1"
    # the env var that holds the bearer key, read at call time so the key stays out of the object
    api_key_env: str = "OPENROUTER_API_KEY"
    # seconds to wait for one call, and fresh attempts after a network or rate-limit error
    timeout: float = 300.0
    max_retries: int = 3
    # optional attribution OpenRouter shows on its dashboard (sent as HTTP-Referer and X-Title)
    site_url: str | None = None
    app_name: str | None = None
    _ready: bool = field(default=False, init=False, repr=False)

    # the two OpenRouter APIs: vision models answer on CHAT, image models on IMAGES
    CHAT_PATH: ClassVar[str] = "/chat/completions"
    IMAGES_PATH: ClassVar[str] = "/images"

    def ensure_init(self) -> None:
        if self._ready:
            return
        self._chat_url = self.base_url + self.CHAT_PATH
        self._images_url = self.base_url + self.IMAGES_PATH
        self._ready = True

class Tool:
    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    _ready: bool = False

    def ensure_init(self) -> None:
        self._ready = True

    def run(self, **args) -> str: ...

    def as_tool(self) -> StructuredTool:
        self.ensure_init()
        return StructuredTool.from_function(
            func=self.run, name=self.name, description=self.description)

class Generator(Model, Tool):
    name = "generate_image"
    description = "Paint water on a reference image. Returns the saved image path."

    def ensure_init(self) -> None:
        if self._ready:
            return
        Model.ensure_init(self)
        self._ready = True

    def generate(
        self,
        prompt: str,
        reference_images: list[Image],
    ) -> Image:
        self.ensure_init()
        ...

    def run(self, prompt: str, reference_image_path: str,
            width: int, height: int) -> str:
        self.ensure_init()
        ...

class ZeroShotGenerator(Tool):
    name = "zero_shot_generate"
    description = "Paint water on a single reference image using the underlying generator. Returns the saved image path."
    model: Generator

    def __init__(self, model: Generator):
        self.model = model

    def ensure_init(self) -> None:
        if self._ready:
            return
        self.model.ensure_init()
        self._ready = True

    def generate(
        self,
        prompt: str,
        reference_image: Image,
    ) -> Image:
        self.ensure_init()
        return self.model.generate(prompt, [reference_image])

    def run(self, prompt: str, reference_image_path: str) -> str:
        self.ensure_init()
        ...

"""
Takes the provided images, crops them to just be the provided bounding box,
passes the provided prompt to a model to guide regeneration of that
area, and then splices the returned image into a new copy of 
`splice_into` in place of the bounded region.

Asserts that all images passed to it are the same dimensions.

This is analogous to scrapbooking, and gives the calling model
the ability to use generative models to do regenerative fill of
a targeted, specific, region of an image.
"""
class CropGenerator(Tool):
    name = "crop_generate"
    description = "Regenerate a bounded region of an image and splice it back into the original. Returns the saved image path."
    model: Generator

    def __init__(self, model: Generator):
        self.model = model

    def ensure_init(self) -> None:
        if self._ready:
            return
        self.model.ensure_init()
        self._ready = True

    def generate(
        self,
        prompt: str,
        reference_images: list[Image],
        splice_into: Image,
        bounding_box: Box,
    ) -> Image:
        self.ensure_init()
        ...

    def run(self, prompt: str, reference_image_paths: list[str],
            splice_into_path: str, bounding_box: Box) -> str:
        self.ensure_init()
        ...

class ThresholdFilter(Tool):
    name = "threshold_filter"
    description = "Threshold a reference image by a channel value. Returns the mask path."

    def generate(
        self,
        reference_images: Image,
        threshold: Callable[[Pixel], bool],
    ) -> Image:
        self.ensure_init()
        ...

    def run(self, reference_image_path: str, channel: str,
            value: int, above: bool) -> str:
        self.ensure_init()
        ...

class OtsuSegmenter(Tool):
    name = "otsu_segment"
    description = "Threshold a reference image with Otsu. Returns the mask path."

    def generate(
        self,
        reference_image: Image,
    ) -> Image:
        self.ensure_init()
        ...

    def run(self, reference_image_path: str) -> str:
        self.ensure_init()
        ...

#Tool = Generator | 


"""
Does `generate` calls based on an input 
"""
class Orchestrator(Model):
    budget: dict[str, int] # { name of tool, allowed calls }
    tools: list[Tool]

    def ensure_init(self) -> None:
        if self._ready:
            return
        Model.ensure_init(self)
        self.tools = [
            Generator("black-forest-labs/flux-3-image-klein"),
            OtsuSegmenter(),
            ThresholdFilter(),
        ]
        for t in self.tools:
            t.ensure_init()
        self._by_name = {t.name: t for t in self.tools}
        if not hasattr(self, "budget"):
            self.budget = {}
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        self._client = OpenAI(
            api_key=os.environ[self.api_key_env],
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        self._llm = ChatOpenAI(
            model=self.model,
            base_url=self.base_url,
            api_key=os.environ[self.api_key_env],
            timeout=self.timeout,
            max_retries=self.max_retries,
        ).bind_tools([t.as_tool() for t in self.tools])
        self._ready = True

    def segment(
        self,
        inputs: list[tuple[str, Image]],
    ) -> Mask:
        self.ensure_init()
        ...

    def generate(
        self,
        input_text: str,
        input_images: list[Image],
    ) -> str:
        self.ensure_init()
        reply = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": input_text}],
        )
        return reply.choices[0].message.content or ""


class Dataset:
    ...

MODELS = {
    "flux_3.1_fast": Generator("black-forest-labs/flux-3-image-klein"),
    "flux_3.1_quality": Generator("black-forest-labs/flux-3-1-image"),
    "nano_banana2.1": Generator("google/gemini-nano-banana-2.1"),
    "kimi_k3.1_pro": Orchestrator("moonshotai/kimi-k3.1-pro"),
    "qwen_3.8_max": Orchestrator("qwen/qwen3.8-max-prime"),
    "claude_opus_5.5": Orchestrator("anthropic/claude-opus-5.5"),
    "qwen_4_35b_a3b": Orchestrator("qwen/qwen4-35b-a3b"),
    "mai_image_2.7_flash": Generator("microsoft/mai-image-2.7-flash"),
}

def main():
    # create basic program here that that:

    print(MODELS["qwen_4_35b_a3b"]
          .generate("what is 2 + 2", []))

    zsg = ZeroShotGenerator(MODELS["mai_image_2.7_flash"])

    img = zsg.generate(
        "take the provided satellite photo and color all water in it bright red",
        Image.load_from(
            "./generic_satellite_photo.jpg",
            "jpg",
            ImageModality.Optical))

    img.write_to("./colored_image.jpg", "jpg")

if __name__ == "__main__":
    main()
