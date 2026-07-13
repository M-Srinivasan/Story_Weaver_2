import os
import json
import time
import urllib.request
import urllib.parse
import random
import litellm

litellm.drop_params = True

OLLAMA_MODEL = "ollama/qwen3:14b"
OLLAMA_API_BASE = "http://192.168.1.16:11434"
COMFYUI_URL = "http://192.168.1.16:8188"

def generate_scene_prompts(chapter_text, num_scenes=2):
    """Uses LLM to extract highly descriptive visual prompts for N key scenes in the chapter."""
    system_prompt = (
        "You are an elite cinematic director and AI image prompt engineer. I will provide you with a chapter from a story. "
        f"Your task is to identify exactly {num_scenes} key moments chronologically and write an extremely strict, highly detailed, "
        "and visually breathtaking prompt for each. These prompts will be fed into a fast AI image model. "
        "RULES FOR PROMPTS: "
        "1. Start with the medium and style (e.g., 'Cinematic movie still, photorealistic, Unreal Engine 5 render, digital illustration, masterpiece'). "
        "2. Strictly describe the lighting (e.g., volumetric lighting, neon glow, chiaroscuro, golden hour, rim lighting). "
        "3. Specify camera angles and lenses (e.g., extreme wide shot, close-up, 35mm lens, depth of field). "
        "4. Describe character appearance, environment, and mood in high fidelity. No vague words. "
        "5. NEVER include UI elements, text, watermarks, or speech bubbles. "
        "6. Keep each prompt between 100 to 150 words of dense, comma-separated keywords and descriptions. "
        "Respond ONLY with a valid JSON array of strings, like this: "
        '["Masterpiece, cinematic movie still, 35mm lens, moody lighting, a cyberpunk hacker...", "Epic wide shot, fantasy landscape..."]'
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Here is the chapter text:\n\n{chapter_text}"}
    ]

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = litellm.completion(
                model=OLLAMA_MODEL,
                messages=messages,
                base_url=OLLAMA_API_BASE,
                temperature=0.7
            )
            raw_text = response.choices[0].message.content.strip()

            # Strip <think> reasoning blocks (qwen3 thinking mode)
            if "<think>" in raw_text:
                raw_text = raw_text.split("</think>")[-1].strip()

            # Clean up markdown JSON blocks if present
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`")
                raw_text = raw_text.replace("json", "", 1).strip()

            prompts = json.loads(raw_text)
            if isinstance(prompts, list) and len(prompts) > 0:
                return prompts[:num_scenes]
        except Exception as e:
            print(f"Error generating scene prompts (Attempt {attempt+1}): {e}")
            time.sleep(2)

    # Fallback if generation fails
    return [
        "A dramatic scene from a novel, epic lighting, cinematic, high detail, 16:9",
        "Characters interacting in a vivid environment, dynamic composition, dramatic shadows"
    ][:num_scenes]


def queue_comfyui_prompt(prompt_text):
    """Queue a z-image-turbo workflow on ComfyUI — 10 steps, AuraFlow/lumina2 architecture."""
    workflow = {
        "9": {
            "inputs": {
                "filename_prefix": "storyweaver",
                "images": ["57:8", 0]
            },
            "class_type": "SaveImage",
            "_meta": {"title": "Save Image"}
        },
        "57:30": {
            "inputs": {
                "clip_name": "qwen_3_4b.safetensors",
                "type": "lumina2",
                "device": "default"
            },
            "class_type": "CLIPLoader",
            "_meta": {"title": "Load CLIP"}
        },
        "57:29": {
            "inputs": {"vae_name": "ae.safetensors"},
            "class_type": "VAELoader",
            "_meta": {"title": "Load VAE"}
        },
        "57:33": {
            "inputs": {
                "conditioning": ["57:27", 0]
            },
            "class_type": "ConditioningZeroOut",
            "_meta": {"title": "ConditioningZeroOut"}
        },
        "57:8": {
            "inputs": {
                "samples": ["57:3", 0],
                "vae": ["57:29", 0]
            },
            "class_type": "VAEDecode",
            "_meta": {"title": "VAE Decode"}
        },
        "57:28": {
            "inputs": {
                "unet_name": "z_image_turbo_bf16.safetensors",
                "weight_dtype": "default"
            },
            "class_type": "UNETLoader",
            "_meta": {"title": "Load Diffusion Model"}
        },
        "57:27": {
            "inputs": {
                "text": prompt_text,
                "clip": ["57:30", 0]
            },
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "CLIP Text Encode (Prompt)"}
        },
        "57:13": {
            "inputs": {
                "width": 896,
                "height": 1152,
                "batch_size": 1
            },
            "class_type": "EmptySD3LatentImage",
            "_meta": {"title": "EmptySD3LatentImage"}
        },
        "57:11": {
            "inputs": {
                "shift": 3,
                "model": ["57:28", 0]
            },
            "class_type": "ModelSamplingAuraFlow",
            "_meta": {"title": "ModelSamplingAuraFlow"}
        },
        "57:3": {
            "inputs": {
                "seed": random.randint(1, 10000000000),
                "steps": 10,
                "cfg": 1,
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "denoise": 1,
                "model": ["57:11", 0],
                "positive": ["57:27", 0],
                "negative": ["57:33", 0],
                "latent_image": ["57:13", 0]
            },
            "class_type": "KSampler",
            "_meta": {"title": "KSampler"}
        }
    }

    data = json.dumps({"prompt": workflow}).encode("utf-8")
    req = urllib.request.Request(
        f"{COMFYUI_URL}/prompt",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read())["prompt_id"]


def get_comfyui_history(prompt_id):
    req = urllib.request.Request(f"{COMFYUI_URL}/history/{prompt_id}")
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read())


def get_comfyui_image(filename, subfolder, folder_type):
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    req = urllib.request.Request(f"{COMFYUI_URL}/view?{url_values}")
    with urllib.request.urlopen(req) as response:
        return response.read()


def generate_image_comfyui(prompt_text, output_path):
    print(f"   [IMG] Sending to ComfyUI (z-image-turbo): {prompt_text[:70]}...")
    try:
        prompt_id = queue_comfyui_prompt(prompt_text)
    except Exception as e:
        print(f"   [IMG] Failed to queue ComfyUI prompt: {e}")
        return False

    # Poll for completion (max 3 minutes)
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            history = get_comfyui_history(prompt_id)
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                for node_id, node_output in outputs.items():
                    if "images" in node_output:
                        image_info = node_output["images"][0]
                        image_data = get_comfyui_image(
                            image_info["filename"],
                            image_info["subfolder"],
                            image_info["type"]
                        )
                        os.makedirs(os.path.dirname(output_path), exist_ok=True)
                        with open(output_path, "wb") as f:
                            f.write(image_data)
                        print(f"   [IMG] Image saved to {output_path}")
                        return True
                if not outputs:
                    print(f"   [IMG] ComfyUI returned empty outputs for {prompt_id}")
                break
        except Exception as e:
            print(f"   [IMG] Polling error: {e}")
        time.sleep(3)
    print(f"   [IMG] Timed out waiting for ComfyUI image.")
    return False


def generate_chapter_images(chapter_text, chapter_number, num_scenes=2):
    print(f"   [IMG] Extracting {num_scenes} scene prompts for chapter {chapter_number}...")
    prompts = generate_scene_prompts(chapter_text, num_scenes)

    images_generated = []
    for i, prompt in enumerate(prompts):
        scene_num = i + 1
        output_path = f"static/images/chapter_{chapter_number}_scene_{scene_num}.png"
        try:
            success = generate_image_comfyui(prompt, output_path)
            if success:
                images_generated.append(f"/static/images/chapter_{chapter_number}_scene_{scene_num}.png")
        except Exception as e:
            print(f"   [IMG] Image generation failed: {e}")

    return images_generated


def generate_cover_image(story_description, book_title):
    print(f"   [IMG] Extracting cover prompt for '{book_title}'...")
    system_prompt = (
        "You are an elite book cover designer and AI prompt engineer. "
        "I will provide a story description and title. "
        "Your task is to write an extremely strict, visually striking, and highly detailed prompt for a book cover background image. "
        "RULES FOR PROMPTS: "
        "1. Start with the artistic style (e.g., 'Masterpiece, award-winning fantasy illustration, photorealistic, 8k resolution, highly detailed'). "
        "2. The image MUST have a strong central focal point and dramatic, cinematic lighting. "
        "3. You MUST leave negative space (empty, clean space) at the top or bottom so the title text can be overlaid later. "
        "4. DO NOT include any actual text, words, letters, logos, or the book title in the prompt itself. "
        "5. Keep the prompt dense with comma-separated descriptive keywords. "
        "Respond ONLY with a valid JSON string (not an array), like this: "
        '"Masterpiece, epic dark fantasy book cover background, lone knight standing on a cliff, volumetric fog, dramatic moonlight, highly detailed, empty dark sky at the top for title space..."'
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Title: {book_title}\n\nDescription: {story_description}"}
    ]

    cover_prompt = "Dramatic book cover, central subject, cinematic lighting, high detail, masterpiece"
    try:
        response = litellm.completion(
            model=OLLAMA_MODEL,
            messages=messages,
            base_url=OLLAMA_API_BASE,
            temperature=0.7
        )
        raw_text = response.choices[0].message.content.strip()

        if "<think>" in raw_text:
            raw_text = raw_text.split("</think>")[-1].strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            raw_text = raw_text.replace("json", "", 1).strip()

        parsed = json.loads(raw_text)
        if isinstance(parsed, str):
            cover_prompt = parsed
    except Exception as e:
        print(f"   [IMG] Error generating cover prompt: {e}")

    output_path = "static/images/cover_image.png"
    try:
        success = generate_image_comfyui(cover_prompt, output_path)
        if success:
            return "/static/images/cover_image.png"
    except Exception as e:
        print(f"   [IMG] Cover image generation failed: {e}")
        
    return None

if __name__ == "__main__":
    test_text = "The ancient dragon awoke from its slumber, stretching its massive wings across the cavern..."
    generate_chapter_images(test_text, 1, num_scenes=1)
