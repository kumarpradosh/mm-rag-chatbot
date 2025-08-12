
# Project Overview

This project demonstrates a simple multimodal pipeline:
1. Generate a caption for an image using a vision-language model (BLIP).
2. Embed the generated caption using a text embedding model (OpenAI Ada-002).
3. Store the embedding in a vector database (FAISS).

---

## 1. image_caption_blip.py: Image Captioning with BLIP

This script generates a textual description (caption) for an image using the BLIP (Bootstrapped Language Image Pretraining) model from Hugging Face Transformers.

### How the Code Works

1. **Download a Sample Image**
   - Downloads a sample image from the internet and saves it locally.
2. **Load BLIP Model and Processor**
   - Loads `BlipProcessor` and `BlipForConditionalGeneration` from Hugging Face.
   - The processor handles pre-processing (resizing, normalization, tensor conversion) and post-processing (decoding model output).
   - The model is a vision-language transformer that generates a caption for the image.
3. **Generate Caption**
   - Opens the image, processes it, and generates a caption.
   - Prints the generated caption.

### Technology and Fundamentals

- **BLIP Model**: Combines a vision encoder (e.g., Vision Transformer) and a language model (Transformer decoder), trained on image-caption pairs.
- **Transformers**: Used for both image and text processing.
- **PyTorch**: Deep learning framework for model inference.

---

## 2. image_caption_embed.py: Embedding and Vector Storage

This script takes a caption (either generated or hardcoded), generates a text embedding using OpenAI's API, and stores the embedding in a FAISS vector database.

### How the Code Works

1. **(Optional) Generate or Hardcode Caption**
   - For testing, the script can use a hardcoded caption instead of generating one.
2. **Get Embedding from OpenAI**
   - Loads the OpenAI API key from a .env file.
   - Uses the OpenAI Python client to generate a text embedding (text-embedding-ada-002).
3. **Store Embedding in FAISS**
   - Stores the embedding in a FAISS index file (faiss.index) for efficient vector search.

### Technology and Fundamentals

- **OpenAI Embeddings**: Converts text into high-dimensional vectors for semantic search and retrieval.
- **FAISS**: A library for efficient similarity search and clustering of dense vectors.

---

## How to Run the Scripts

1. **Install dependencies**
   ```sh
   pip install -r requirements.txt
   ```

2. **Set up your OpenAI API key**
   - Create a `.env` file in the project directory with the following content:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     ```

3. **Run the image captioning script**
   ```sh
   python image_caption_blip.py
   ```
   - This will print a generated caption for the sample image.

4. **Run the embedding and storage script**
   ```sh
   python image_caption_embed.py
   ```
   - This will embed the caption and store it in a FAISS index.

---
