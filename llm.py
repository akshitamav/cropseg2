# Talks to the models: Gemini, ChatGPT and Claude through LangChain; OpenRouter through its HTTP API (two models at once:
# the image model paints, the text model writes the critiques). Only Gemini has been tested on the real API
# The methods use two functions:
#   paint(prompt, images, size)   a picture back, with the water painted (blue, or magenta on the optical pictures)
#   ask(prompt, images)           text back
# provider "fake" calls nothing and costs nothing, results go to runs/fake/. It paints the darkest pixels, and on purpose
# misbehaves the way real models do (FAKE_PAINTS, FAKE_ANSWERS): no picture, a picture of another size, boxes in other
# formats and scales, unreadable answers, critiques that say "radar" or "blue". selftest.py checks every one is handled
# The model's picture is used as it comes back: only resized to the input's size when it is another size, and the output says so
# LangChain retries network errors by itself (max_retries). A rate limit that outlasts those is waited out here (RATE_WAITS)
# LangChain, httpx and the keys are only loaded on the first call, so the analysis scripts can import this file without them
import base64
import io
import itertools
import json
import math
import os
import re
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
import numpy as np
from PIL import Image
from masks import overlay, polygons_to_mask
from prompts import OUTLINE_NOTE

if TYPE_CHECKING: # LangChain is only loaded on the first call, these are for the type checker only
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import Runnable

# provider => the model that paints (image role), and the model that writes the critiques (text role).
# OpenRouter needs both: FLUX.2 Klein only makes pictures, DeepSeek only writes text (it reads the pictures it is shown).
# The other providers use one model for both roles; --critic-model overrides the text role for any provider
MODELS: dict[str, str] = {"gemini": "gemini-nano-banana-2.1", "openrouter": "black-forest-labs/flux.2-klein-4b",
                          "chatgpt": "gpt-4o", "claude": "claude-opus-5-5", "fake": "fake"}
CRITIC_MODELS: dict[str, str] = {"gemini": "gemini-nano-banana-2.1", "openrouter": "deepseek/deepseek-v4.1-flash-1017",
                                 "chatgpt": "gpt-4o", "claude": "claude-opus-5-5", "fake": "fake"}
PROVIDERS = tuple(MODELS)
provider: str = "gemini" # the one in use
model_overrides: dict[str, str] = {} # --model per provider, set by llm.use
critic_overrides: dict[str, str] = {} # --critic-model per provider, set by llm.use
MAX_SIDE = 1536 # bigger images are shrunk before sending (the output says so; the 60 test images are 512 x 512)
paint_color = "blue" # the colour the water is painted in (masks.COLORS), run.py sets magenta for the optical pictures
rewrite: Callable[[str], str] | None = None # a function applied to every prompt before it is sent, run.py sets one for the optical pictures
last_model_version = "" # the model version the last reply reported (response_metadata["model_name"]), data.Run saves it per step
last_reply = "" # the file format, mode and size of the last picture a model sent (e.g. "PNG RGB 1024x1024"), data.Run saves it per
                # step: a JPEG blurs the painted edges, an RGBA one is read without its transparency, and the bytes are not kept

# Words in an error that mean the money ran out. Not "exceeded your current quota": Gemini says that for a per-minute
# rate limit too (OpenAI's real one also says insufficient_quota, which is listed)
OUT_OF_CREDITS = ("prepayment", "credits are depleted", "insufficient_quota", "credit balance is too low",
                  "insufficient credits", "spend limit")
# Words in an error that mean a rate limit, waited out with these pauses (seconds) before the call fails
RATE_LIMITED = ("429", "resource_exhausted", "rate limit", "rate_limit", "too many requests")
RATE_WAITS = (30, 60, 120, 240)

# A run stops on these (run.py), the methods never catch them
class StopRun(Exception):
    pass

class OutOfCredits(StopRun): # the money ran out
    pass

class ServiceDown(StopRun): # MAX_FAILS_IN_A_ROW calls failed one after the other: an outage, a bad key or a bad model name
    pass

# The model call failed: an API or network error, no picture, an unreadable picture, no outlines. Raised only here, so the
# methods can turn exactly these into a logged step (methods.tried, methods.retried); any other error is a bug in our code and crashes
class CallFailed(Exception):
    pass

# The loop methods turn a failed call into a step that changes nothing (methods.py). So that an outage cannot fill the runs
# with such steps, this many failures in a row stop the run instead
MAX_FAILS_IN_A_ROW = 5
fails_in_a_row = 0

# Chooses the provider, and optionally another model for the image role and for the text role (e.g.
# --model black-forest-labs/flux.2-klein-4b --critic-model deepseek/deepseek-v4.1-flash-1017)
def use(name: str, model: str | None = None, critic_model: str | None = None) -> None:
    global provider
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider '{name}', use one of {PROVIDERS}")
    provider = name
    if model:
        model_overrides[name] = model
    if critic_model:
        critic_overrides[name] = critic_model

# The two model names in use: the image role (paint) and the text role (ask, the critics)
def model_name() -> str:
    return model_overrides.get(provider, MODELS[provider])

def critic_name() -> str:
    return critic_overrides.get(provider, CRITIC_MODELS[provider])

# A model name as one folder name (OpenRouter's names contain a "/"). data.py builds runs/<label>/...
def model_folder(model: str | None = None) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model or model_name())

# "generator, critic ..." for the run's output
def roles() -> str:
    return model_name() if critic_name() == model_name() else f"{model_name()} + critic {critic_name()}"

OPENROUTER_IMAGES = "https://openrouter.ai/api/v1/images" # FLUX.2 Klein and the other image models
OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions" # DeepSeek and the other text models
OPENROUTER_TIMEOUT = 300.0 # seconds: a picture can take 90 s or more
# The aspect ratios flux.2-klein-4b accepts (openrouter.ai/api/v1/images/models). The output is resized to the input's size
# when it is another size, and draw() prints that
OPENROUTER_RATIOS: tuple[tuple[str, float], ...] = (("1:1", 1.0), ("4:3", 4 / 3), ("3:4", 3 / 4), ("3:2", 3 / 2), ("2:3", 2 / 3),
                                                    ("16:9", 16 / 9), ("9:16", 9 / 16), ("21:9", 21 / 9))
# Model-specific Images API fields. flux-3-image does not list output_format (its /endpoints record, 2026-12-01), so it is
# omitted there and the reply's actual format is recorded. 768 px is $0.041 per picture instead of $0.048 at 1K (budget)
OPENROUTER_OUTPUT_FORMATS: dict[str, str] = {"black-forest-labs/flux.2-klein-4b": "png"}
OPENROUTER_RESOLUTIONS: dict[str, str] = {"black-forest-labs/flux-3-image": "768"}

# The LangChain chat model of a provider and model name, draws=True means it may answer with a picture
@cache
def chat_model(name: str, model: str, draws: bool) -> Runnable[LanguageModelInput, AIMessage]:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env") # the API keys
    if name == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, response_modalities=["IMAGE", "TEXT"] if draws else ["TEXT"], max_retries=3)
    if name == "chatgpt":
        from langchain_openai import ChatOpenAI
        chat = ChatOpenAI(model=model, max_retries=3)
        # PNG asked for explicitly: a JPEG blurs the painted edges. Gemini cannot be asked (output_mime_type is Vertex AI only,
        # google-genai 2.33.0 types.ImageConfig), so its format is only recorded (last_reply)
        return chat.bind_tools([{"type": "image_generation", "quality": "medium", "output_format": "png"}]) if draws else chat
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=model, max_tokens=16000, max_retries=3) # type: ignore[call-arg] # pydantic aliases: the fields are model_name and max_tokens_to_sample

# Shrinks an image if its long side is above MAX_SIDE
def shrink(image: Image.Image) -> Image.Image:
    scale = MAX_SIDE / max(image.size)
    if scale >= 1:
        return image
    print(f"    input {image.width}x{image.height} shrunk to {round(image.width * scale)}x{round(image.height * scale)} before sending", flush=True)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)

# The errors the providers' libraries raise for a failed call (API, quota, network), checked in the installed versions:
# google-genai, langchain-google-genai and langchain-core wrap Gemini's; openai and anthropic have one base each; httpx = network.
# Only these become CallFailed: any other error (a TypeError from how we built the message, ...) is a bug in our code and crashes
def provider_errors() -> tuple[type[Exception], ...]:
    import anthropic
    import google.genai.errors
    import httpx
    import openai
    from langchain_core.exceptions import ModelError
    from langchain_google_genai._common import GoogleGenerativeAIError
    return (google.genai.errors.APIError, GoogleGenerativeAIError, ModelError, openai.OpenAIError, anthropic.AnthropicError,
            httpx.HTTPError)

# Runs a call through the providers' errors: a rate limit is waited out (RATE_WAITS), credits used up stop the run,
# anything else is a failed model call. Shared by LangChain and OpenRouter
def retrying[T](call: Callable[[], T]) -> T:
    for wait in (*RATE_WAITS, None):
        try:
            return call()
        except provider_errors() as e:
            message = str(e).lower()
            if any(words in message for words in OUT_OF_CREDITS):
                raise OutOfCredits(str(e)) from e
            if wait is None or not any(words in message for words in RATE_LIMITED):
                raise CallFailed(f"{type(e).__name__}: {e}") from e
            print(f"    rate limited, waiting {wait} s", flush=True)
            time.sleep(wait)
    raise AssertionError("not reached: the last wait is None, and that pass returns or raises")


# Sends the images and then the prompt through LangChain, returns the model's reply
def send(prompt: str, images: list[Image.Image], draws: bool, model: str | None = None) -> AIMessage:
    global last_model_version
    from langchain_core.messages import HumanMessage
    parts: list[str | dict[Any, Any]] = []
    for image in images:
        buffer = io.BytesIO()
        shrink(image).save(buffer, format="PNG")
        parts.append({"type": "image", "base64": base64.b64encode(buffer.getvalue()).decode(), "mime_type": "image/png"})
    parts.append({"type": "text", "text": prompt})
    model = model or (model_name() if draws else critic_name())
    reply = retrying(lambda: chat_model(provider, model, draws).invoke([HumanMessage(content=parts)]))
    # langchain-google-genai 4.4.2 puts the API's model_version here (chat_models.py, _response_to_result)
    last_model_version = reply.response_metadata.get("model_name", "")
    return reply


# ---------------------------------------------------------------- OpenRouter (images: /api/v1/images, text: /api/v1/chat/completions)

def openrouter_key() -> str:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env") # the API keys
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set: put it in .env (see .env.example)")
    return key

# An image as a data URL, shrunk like every other input (MAX_SIDE; never active on the 512 px test images)
def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    shrink(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

# One JSON answer from OpenRouter. 402 stops the run (no credits); every other HTTP error is a failed call, and one that
# says "rate limit" or "429" is waited out by retrying()
def openrouter_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    import httpx
    response = httpx.post(url, json=payload, headers={"Authorization": f"Bearer {openrouter_key()}"}, timeout=OPENROUTER_TIMEOUT)
    if response.status_code == 402 or (response.status_code == 403 and any(
            word in response.text.lower() for word in ("credit", "limit", "budget"))): # no money left, including a key's cap
        raise OutOfCredits(f"OpenRouter: {response.text[:500]}")
    if response.status_code >= 400:
        message = f"{response.status_code} {response.reason_phrase}: {response.text[:1000]}"
        raise httpx.HTTPStatusError(message, request=response.request, response=response)
    try:
        body = response.json()
    except ValueError as e:
        raise CallFailed(f"OpenRouter answered without JSON ({type(e).__name__}: {e})") from e
    if not isinstance(body, dict):
        raise CallFailed(f"OpenRouter answered {type(body).__name__}, not a JSON object")
    return body

def openrouter_get(url: str) -> bytes:
    import httpx
    response = httpx.get(url, timeout=OPENROUTER_TIMEOUT)
    response.raise_for_status()
    return response.content

# OpenRouter chat replies put the answer in content: a string, or a list of parts (take their text)
def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    texts.append(text)
        return "\n".join(texts)
    return ""

# Text answer from the text model (the critics), with the pictures before the prompt
def openrouter_ask(prompt: str, images: list[Image.Image], model: str | None = None) -> str:
    global last_model_version
    model = model or critic_name()
    parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": data_url(image)}} for image in images]
    parts.append({"type": "text", "text": prompt})
    body = retrying(lambda: openrouter_json(OPENROUTER_CHAT, {"model": model, "messages": [{"role": "user", "content": parts}]}))
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise CallFailed(f"OpenRouter answered without a text reply: {str(body)[:300]}") from e
    text = message_text(content).strip()
    if not text:
        raise CallFailed("OpenRouter answered with an empty text reply")
    last_model_version = str(body.get("model") or model)
    return text

# The aspect ratio of the picture closest to the input's (flux.2-klein-4b's allowed values). The reply is resized to the
# input's size when it differs, and draw() prints that
def aspect_ratio(size: tuple[int, int]) -> str:
    width, height = size
    return min(OPENROUTER_RATIOS, key=lambda pair: abs(math.log((width / height) / pair[1])))[0]

# The picture bytes in an Images API reply: inline base64, else the signed URL
def openrouter_picture(body: dict[str, Any]) -> bytes:
    data = body.get("data")
    if not isinstance(data, list) or not data:
        raise CallFailed(f"OpenRouter answered without a picture: {str(body)[:300]}")
    item = data[0]
    if not isinstance(item, dict):
        raise CallFailed(f"OpenRouter answered a {type(item).__name__}, not a picture record")
    encoded = item.get("b64_json")
    if isinstance(encoded, str) and encoded:
        try:
            return base64.b64decode(encoded)
        except ValueError as e:
            raise CallFailed(f"OpenRouter's picture is not valid base64 ({e})") from e
    url = item.get("url")
    if isinstance(url, str) and url:
        return retrying(lambda: openrouter_get(url))
    raise CallFailed(f"OpenRouter answered without picture bytes: {str(item)[:300]}")

# Picture back from the image model: the input pictures are sent as references, the prompt asks for the paint
def openrouter_paint(prompt: str, images: list[Image.Image]) -> Image.Image:
    global last_model_version
    payload: dict[str, Any] = {"model": model_name(), "prompt": prompt, "response_format": "b64_json",
                               "aspect_ratio": aspect_ratio(images[0].size)}
    if output_format := OPENROUTER_OUTPUT_FORMATS.get(model_name()):
        payload["output_format"] = output_format
    if resolution := OPENROUTER_RESOLUTIONS.get(model_name()):
        payload["resolution"] = resolution
    if images:
        payload["input_references"] = [{"type": "image_url", "image_url": {"url": data_url(image)}} for image in images]
    body = retrying(lambda: openrouter_json(OPENROUTER_IMAGES, payload))
    try: # a malformed reply (no picture, bad base64, bytes that are not an image, a cut-off image) is the model's failure
        picture = Image.open(io.BytesIO(openrouter_picture(body)))
        picture.load()
    except (OSError, ValueError) as e:
        raise CallFailed(f"OpenRouter answered with an unreadable picture: {type(e).__name__}: {e}") from e
    last_model_version = str(body.get("model") or model_name())
    return picture

# The prompt as it is sent: the template with the SAR words swapped (run.py, optical pictures), THEN the values put in.
# So a critic's words passed in `fill` are sent as the critic wrote them
def prompt_of(template: str, fill: dict[str, str]) -> str:
    template = rewrite(template) if rewrite else template
    return template.format(**fill) if fill else template

# Runs one call, counting failed calls in a row (MAX_FAILS_IN_A_ROW). Errors other than CallFailed pass through uncounted
def counted[T](call: Callable[[], T]) -> T:
    global fails_in_a_row
    try:
        result = call()
    except CallFailed as e:
        fails_in_a_row += 1
        if fails_in_a_row >= MAX_FAILS_IN_A_ROW:
            raise ServiceDown(f"{fails_in_a_row} calls in a row failed, the last: {type(e).__name__}: {e}") from e
        raise
    fails_in_a_row = 0
    return result

# Text answer to a question about the images, all text parts of the reply (Gemini can split one answer into several;
# keeping only the last one cut answers short. The critic parsers take the last box if a draft comes first)
def ask(template: str, images: list[Image.Image], **fill: str) -> str:
    prompt = prompt_of(template, fill)
    return counted(lambda: ask_as_is(prompt, images))

def ask_as_is(prompt: str, images: list[Image.Image], model: str | None = None) -> str:
    global last_model_version
    if provider == "fake":
        last_model_version = "fake"
        return fake_answer(images[0].size)
    if provider == "openrouter":
        return openrouter_ask(prompt, images, model)
    return send(prompt, images, draws=False, model=model).text.strip()

# ---- the fake model. Each misbehaviour comes back on a fixed rhythm of calls, so a run of a few images meets all of them
fake_paints, fake_asks = itertools.count(1), itertools.count(1)
FAKE_PAINTS = {7: "no picture", 11: "another shape", 5: "twice the size"} # every 7th, 11th, 5th paint call (7 first)
FAKE_ANSWERS = [ # the critic's answers in turn, (x1, y1, x2, y2) filled in. Every 9th answer is a failed call instead
    "Action: ADD\nRegion: a dark patch\nBoundingBox: x1={x1}, y1={y1}, x2={x2}, y2={y2}\nImageSize: width={w}, height={h}",
    "Action: REMOVE\nBoundingBox: [ymin, xmin, ymax, xmax] = [{y1}, {x1}, {y2}, {x2}]", # Gemini's own order, labelled
    "**Action:** ADD\n**BoundingBox:** (x1, y1) = ({x1}, {y1}), (x2, y2) = ({x2}, {y2})",
    "Action: ADD\nBoundingBox: x1=100, y1=600, x2=400, y2=900", # a 0..1000 box, outside the image: refused
    "The segmentation looks reasonable overall.", # no box: nothing changes
    'Action: ADD\nBoundingBox: {{"box_2d": [{y1}, {x1}, {y2}, {x2}]}}', # Gemini's own 0..1000 format: refused
    "The radar shadow is fine, but the dark blue lake at top-left was missed.\nAction: ADD\nBoundingBox: x1={x1}, y1={y1}, x2={x2}, y2={y2}",
    "Draft: Action: REMOVE BoundingBox: x1=1, y1=1, x2=9, y2=9\n\nFinal:\nAction: ADD\nBoundingBox: x1={x1}, y1={y1}, x2={x2}, y2={y2}",
]

def fake_answer(size: tuple[int, int]) -> str:
    n = next(fake_asks)
    if n % 9 == 0:
        raise CallFailed("fake critic call failed")
    w, h = size
    return FAKE_ANSWERS[n % len(FAKE_ANSWERS)].format(x1=w // 5, y1=h // 4, x2=w // 3, y2=h // 2, w=w, h=h)

# The darkest 15 to 35% of the first image painted, a different share on every call like a real model
def fake_picture(images: list[Image.Image], size: tuple[int, int]) -> Image.Image:
    n = next(fake_paints)
    if n % 7 == 0:
        raise CallFailed("fake answered without a picture")
    gray = np.asarray(images[0].convert("L"), dtype=float)
    share = np.random.default_rng(n).uniform(15, 35) # seeded by the call number, so fake runs repeat exactly
    picture = overlay(images[0], gray < np.percentile(gray, share), paint_color) # at the size it was sent, like a real model
    if n % 11 == 0:
        return picture.resize((picture.width, round(picture.height * 1.3)))
    if n % 5 == 0:
        return picture.resize((picture.width * 2, picture.height * 2)) # as Gemini does: 1024 x 1024 for a 512 x 512 input
    return picture

# The picture in a reply. Each provider puts it in a different place in the reply
def find_picture(reply: AIMessage) -> bytes:
    blocks = reply.content if isinstance(reply.content, list) else []
    blocks = [b for b in blocks if isinstance(b, dict)] + reply.additional_kwargs.get("tool_outputs", [])
    for block in blocks:
        if block.get("type") == "image_url": # Gemini
            return base64.b64decode(block["image_url"]["url"].split(",", 1)[1])
        if block.get("type") == "image": # standard LangChain picture
            return base64.b64decode(block["base64"])
        if block.get("type") == "image_generation_call": # ChatGPT
            return base64.b64decode(block["result"])
    raise CallFailed(f"{provider} answered without a picture")

# Claude: asks for outlines of the water, fills them in, returns the first image with the water in our colour
def paint_with_outlines(prompt: str, images: list[Image.Image]) -> Image.Image:
    first = images[0]
    sent = shrink(first)
    text = ask_as_is(OUTLINE_NOTE.format(w=sent.width, h=sent.height) + prompt, images, model=model_name()) # prompt is filled in already
    grow = first.width / sent.width # the coordinates are for the shrunk image, this brings them back

    def point(x: Any, y: Any) -> list[float]: # two numbers (or numbers written as text; not true/false), finite, inside the picture (2 px slack, as for boxes)
        if isinstance(x, bool) or isinstance(y, bool):
            raise ValueError(f"point ({x!r}, {y!r}) is not two numbers")
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y) and -2 <= x <= sent.width + 2 and -2 <= y <= sent.height + 2):
            raise ValueError(f"point ({x}, {y}) is not inside the {sent.width} x {sent.height} picture")
        return [x * grow, y * grow]

    def original_size(shapes: list[list[list[Any]]]) -> list[list[list[float]]]:
        return [[point(x, y) for x, y in shape] for shape in shapes]
    try: # anything malformed (no JSON, no polygons, points that are not two numbers) is a failed call, not a crash
        found = re.search(r"\{.*\}", text, re.S) # the JSON part, even if there are words around it
        if found is None:
            raise ValueError("no JSON in the answer")
        answer = json.loads(found.group(0))
        holes = answer.get("holes")
        holes = [] if holes is None else holes # missing or null: none; {} or "" are not a list and are refused below
        if not isinstance(answer.get("polygons"), list) or not isinstance(holes, list):
            raise ValueError("polygons (and holes, if given) must be lists")
        values = [float(v) for shape in answer["polygons"] for p in shape for v in p]
        if values and all(abs(v) <= 1 for v in values):
            raise ValueError("every coordinate is between -1 and 1: fractions of the picture, not the pixels asked for")
        mask = polygons_to_mask(original_size(answer["polygons"]), original_size(holes), first.size)
    except (AttributeError, ValueError, KeyError, TypeError) as e:
        raise CallFailed(f"Claude did not answer with usable outlines ({type(e).__name__}: {e}): {text[:200]!r}") from e
    return overlay(first, mask, paint_color)

# Picture back with the water painted. It is used as the model sent it, except: when it is not `size` (the input's size, or the
# crop's), it is resized to `size` so it can be compared pixel by pixel with the input, and the output says so. Nothing else is
# done to it (converting to RGB only reads its colours, a picture with transparency is read without it: last_reply has its mode)
def paint(template: str, images: list[Image.Image], size: tuple[int, int], **fill: str) -> Image.Image:
    prompt = prompt_of(template, fill)
    return counted(lambda: draw(prompt, images, size))

def draw(prompt: str, images: list[Image.Image], size: tuple[int, int]) -> Image.Image:
    global last_model_version, last_reply
    if provider == "claude":
        picture = paint_with_outlines(prompt, images)
        last_reply = "outlines"
    elif provider == "fake":
        last_model_version = "fake"
        picture = fake_picture(images, size)
        last_reply = f"fake {picture.mode} {picture.width}x{picture.height}"
    elif provider == "openrouter":
        picture = openrouter_paint(prompt, images)
        last_reply = f"{picture.format} {picture.mode} {picture.width}x{picture.height}"
    else:
        reply = send(prompt, images, draws=True)
        try: # a malformed reply (missing keys, bad base64, bytes that are not an image, a cut-off image) is the model's failure, not ours
            picture = Image.open(io.BytesIO(find_picture(reply)))
            picture.load() # Image.open reads only the header: the pixels of a cut-off picture fail here, inside the try
        except (KeyError, IndexError, ValueError, OSError) as e:
            raise CallFailed(f"{provider} answered with an unreadable picture: {type(e).__name__}: {e}") from e
        last_reply = f"{picture.format} {picture.mode} {picture.width}x{picture.height}"
    picture = picture.convert("RGB")
    if picture.size != size:
        print(f"    the model's picture is {picture.width}x{picture.height}, resized to {size[0]}x{size[1]} to compare it with the input", flush=True)
        picture = picture.resize(size, Image.Resampling.BILINEAR)
    return picture
