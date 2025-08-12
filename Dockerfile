# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the code
COPY . .

# (Optional) Set environment variables, e.g. for OpenAI key
# ENV OPENAI_API_KEY=your_openai_api_key_here

# Default command (can be overridden)
CMD ["python", "image_caption_blip.py"]
