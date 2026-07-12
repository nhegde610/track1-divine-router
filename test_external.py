import os
import sys
import logging

# Configure logging to see the details of the call, retries, and errors
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout
)

# Import config and llm_client from the current codebase
import config
import llm_client

def run_test():
    print("=" * 60)
    print("Testing External LLM Call via llm_client.chat_external")
    print("=" * 60)
    
    # Resolve API Key
    api_key = os.environ.get("FIREWORKS_API_KEY", "fw_9UFmcpxao9ii3F2ppmPENb").strip()
    if not api_key:
        print("ERROR: FIREWORKS_API_KEY environment variable is not set or is empty.")
        print("Please run the script by providing the API key in the environment, e.g.:")
        print("  FIREWORKS_API_KEY=\"your_api_key_here\" python test_external.py")
        sys.exit(1)
        
    # Re-assign config variables to ensure they are updated with the provided env
    config.FIREWORKS_API_KEY = api_key
    
    # Resolve Base URL
    base_url = os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1/chat/completions").strip()
    if base_url:
        config.FIREWORKS_BASE_URL = base_url
        print(f"Using custom FIREWORKS_BASE_URL: {base_url}")
    else:
        print(f"Using default FIREWORKS_BASE_URL: {config.FIREWORKS_BASE_URL or 'https://api.fireworks.ai/v1'}")
        
    # Model definition as instructed
    model_name = "accounts/fireworks/models/kimi-k2p7-code"
    print(f"Model: {model_name}")
    
    # Code-generation prompt
    code_prompt = "Write a Python function to compute the first n Fibonacci numbers."
    messages = [
        {"role": "user", "content": code_prompt}
    ]
    
    print(f"Prompt: {code_prompt}")
    print("-" * 60)
    print("Sending request...")
    
    try:
        response = llm_client.chat_external(
            model=model_name,
            messages=messages,
            max_tokens=300,
            temperature=0.2
        )
        
        print("\nSuccess! Raw Response Received:")
        import pprint
        pprint.pprint(response)
        
        print("-" * 60)
        choices = response.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content", "")
            print("Generated Code / Response content:")
            print(content)
        else:
            print("WARNING: Response received but 'choices' list is empty.")
            
    except Exception as e:
        print(f"\nFailed to make external call: {e}")
        print("Please check your API key, Base URL, network connection, or rate limits.")

if __name__ == "__main__":
    run_test()
