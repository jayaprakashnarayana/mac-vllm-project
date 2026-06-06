import os
import sys
import json
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

app = FastAPI(title="M4 Max Local LLM Server")

# Enable CORS for frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = "./qwen2.5-0.5b-mlx-4bit"

print(f"--- Starting local LLM Server ---")
print(f"Loading quantized MLX model from {MODEL_DIR}...")
try:
    # Load model and tokenizer. Since M4 unified memory is shared, this runs directly on the GPU.
    model, tokenizer = load(MODEL_DIR)
    print("Model loaded successfully on Apple Silicon GPU!")
except Exception as e:
    print(f"Error loading model: {e}", file=sys.stderr)
    print("Did you run serve_mlx.sh to convert the model? Trying to convert automatically...", file=sys.stderr)
    # We will let the script fail, or we can handle it. Let's exit so serve_mlx.sh handles conversion first.
    sys.exit(1)

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/", response_class=HTMLResponse)
async def get_index():
    try:
        dir_path = os.path.dirname(os.path.realpath(__file__))
        index_path = os.path.join(dir_path, "index.html")
        with open(index_path, "r") as f:
            return f.read()
    except Exception as e:
        return f"HTML File Not Found: {e}"

@app.get("/benchmarks.html", response_class=HTMLResponse)
async def get_benchmarks():
    try:
        dir_path = os.path.dirname(os.path.realpath(__file__))
        benchmarks_path = os.path.join(dir_path, "benchmarks.html")
        with open(benchmarks_path, "r") as f:
            return f.read()
    except Exception as e:
        return f"<html><head><title>Benchmarks Not Found</title><style>body {{ font-family: sans-serif; padding: 40px; background: #f9f8f6; color: #191919; }} code {{ background: #f3f0ea; padding: 3px 6px; border-radius: 4px; }}</style></head><body><h2>Benchmarks HTML File Not Found</h2><p>Please run the benchmarks first using <code>./run_guidellm.sh</code> to generate the report file.</p><p>Error detail: {e}</p></body></html>"

@app.get("/v1/models")
async def get_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
                "object": "model",
                "created": 1717644780,
                "owned_by": "mlx-lm"
            }
        ]
    }

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    max_tokens = body.get("max_tokens", 512)
    temperature = body.get("temperature", 0.7)
    top_p = body.get("top_p", 1.0)
    sampler = make_sampler(temp=temperature, top_p=top_p)
    
    # Clean and sanitize messages to ensure content is always a string
    cleaned_messages = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    text_parts.append(part["text"])
                elif isinstance(part, str):
                    text_parts.append(part)
            content = "\n".join(text_parts)
        elif not isinstance(content, str):
            content = str(content) if content is not None else ""
        cleaned_messages.append({
            "role": msg.get("role", "user"),
            "content": content
        })

    # Render chat messages using the model's tokenizer chat template
    prompt = tokenizer.apply_chat_template(cleaned_messages, add_generation_prompt=True)
    
    if stream:
        async def event_generator():
            # stream_generate is a blocking generator. To keep FastAPI fully responsive,
            # we iterate over it. Since this runs on the main event loop thread,
            # it has access to the active Metal stream on the main thread, avoiding the MLX Thread stream error!
            try:
                for chunk in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
                    data = {
                        "choices": [{
                            "delta": {"content": chunk.text},
                            "finish_reason": chunk.finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": chunk.prompt_tokens,
                            "prompt_tps": chunk.prompt_tps,
                            "completion_tokens": chunk.generation_tokens,
                            "generation_tps": chunk.generation_tps
                        }
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                # End of stream marker
                yield "data: [DONE]\n\n"
            except Exception as e:
                # Catch any generator exceptions and yield error block
                err_data = {
                    "choices": [{
                        "delta": {"content": f"\n\n[Generation Error: {str(e)}]"},
                        "finish_reason": "error"
                    }]
                }
                yield f"data: {json.dumps(err_data)}\n\n"
                yield "data: [DONE]\n\n"
            
        return StreamingResponse(event_generator(), media_type="text/event-stream")
    else:
        # Non-streaming implementation
        try:
            full_text = ""
            last_chunk = None
            for chunk in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
                full_text += chunk.text
                last_chunk = chunk
            
            usage = {}
            if last_chunk is not None:
                usage = {
                    "prompt_tokens": last_chunk.prompt_tokens,
                    "prompt_tps": last_chunk.prompt_tps,
                    "completion_tokens": last_chunk.generation_tokens,
                    "generation_tps": last_chunk.generation_tps
                }
            
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": full_text
                    },
                    "finish_reason": "stop"
                }],
                "usage": usage
            }
        except Exception as e:
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": f"[Error generating response: {str(e)}]"
                    },
                    "finish_reason": "error"
                }]
            }

if __name__ == "__main__":
    print("=== Starting M4 Max LLM Server ===")
    print("Serving Chat UI at: http://localhost:8000")
    print("Serving API endpoints at: http://localhost:8000/v1")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
