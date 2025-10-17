import sys
import os
import subprocess
from pathlib import Path

def start_backend():
    """Start the FastAPI backend server"""
    try:
        # Get the directory where this script is located
        current_dir = Path(__file__).parent
        
        # Path to the API script
        api_script = current_dir / "api.py"
        
        if not api_script.exists():
            print(f"Error: API script not found at {api_script}")
            return False
        
        # Change to the backend directory
        os.chdir(current_dir)
        
        # Start the API server
        print(f"Starting backend from {current_dir}")
        subprocess.run([sys.executable, str(api_script)], check=True)
        return True
        
    except Exception as e:
        print(f"Error starting backend: {e}")
        return False

if __name__ == "__main__":
    start_backend()
