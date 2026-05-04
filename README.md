# Titan AI Studio  
A local, modern GUI application for chatting with and training AI models using PyTorch and Hugging Face Transformers. Everything runs entirely offline on your machine.  

![Screenshot](screenshot.png)

## Installation & Execution (Linux / macOS)  
Since modern Linux distributions block system-wide `pip` installations, you must use a virtual environment. Open your terminal in the project folder and run the following commands in order:  

### 1. Setup Environment  
```bash  
\# Create a virtual environment named '.venv'  
python3 -m venv .venv  
\# Activate the virtual environment  
source .venv/bin/activate
```
_(Your terminal prompt should now start with (.venv))._

### 2\. Install Dependencies

```Bash

\# Install the required Python packages  
pip install customtkinter torch transformers
```
### 3\. Run the App

```Bash

\# Start Titan AI Studio  
python main.py
```
**Note for Future Use:**

Whenever you close the terminal and want to run the app again later, you only need to activate the environment and run the script:

```Bash

source .venv/bin/activate  
python main.py
```
