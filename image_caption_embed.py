import requests
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
import openai
import faiss
import numpy as np
import os
from dotenv import load_dotenv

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

# Get embedding from OpenAI API
def get_openai_embedding(text, api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        input=text,
        model="text-embedding-ada-002"
    )
    embedding = response.data[0].embedding
    return np.array(embedding, dtype=np.float32)

# Store embedding in FAISS index
def store_embedding_faiss(embedding, index_path="faiss.index"):
    dim = len(embedding)
    if os.path.exists(index_path):
        index = faiss.read_index(index_path)
    else:
        index = faiss.IndexFlatL2(dim)
    index.add(np.expand_dims(embedding, axis=0))
    faiss.write_index(index, index_path)
    print(f"Embedding stored in {index_path}")

if __name__ == "__main__":
    # Load environment variables from .env file
    load_dotenv()

    # sample_url = "https://images.unsplash.com/photo-1519125323398-675f0ddb6308"
    # image_path = "sample.jpg"
    # download_sample_image(sample_url, image_path)
    # processor, model = load_blip_model()
    # caption = generate_caption(image_path, processor, model)
    # print(f"Generated Caption: {caption}")

    # Hardcoded caption for testing
    caption = "A red sports car parked on a beach road."
    print(f"Generated Caption (hardcoded): {caption}")

    # Set your OpenAI API key here
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "sk-..."
    if OPENAI_API_KEY == "sk-...":
        print("Please set your OpenAI API key in the script or as an environment variable 'OPENAI_API_KEY'.")
    else:
        embedding = get_openai_embedding(caption, OPENAI_API_KEY)
        store_embedding_faiss(embedding)
