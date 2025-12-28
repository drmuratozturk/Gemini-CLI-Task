# Stage 1: Base Image
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies
# ffmpeg is required by openai-whisper for audio processing
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg

# Copy the requirements file first to leverage Docker's layer caching
COPY ./requirements.txt /app/requirements.txt

# Install Python dependencies
# Using --no-cache-dir to reduce image size
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application source code
COPY ./app /app/app
COPY ./data /app/data

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
# Use --host 0.0.0.0 to make it accessible from outside the container
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
