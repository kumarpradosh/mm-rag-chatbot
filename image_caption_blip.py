import requests
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# Download a sample image
def download_sample_image(url, filename):
    response = requests.get(url)
    with open(filename, 'wb') as f:
        f.write(response.content)

# Load BLIP model and processor
def load_blip_model():
    processor = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base')
    model = BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base')
    return processor, model

# Generate caption for an image
def generate_caption(image_path, processor, model):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

if __name__ == "__main__":
    sample_url = "https://images.unsplash.com/photo-1519125323398-675f0ddb6308"
    image_path = "sample.jpg"
    download_sample_image(sample_url, image_path)
    processor, model = load_blip_model()
    caption = generate_caption(image_path, processor, model)
    print(f"Generated Caption: {caption}")
