
# Autonomous AI Data Analyst (Intel XPU Optimized)

An end-to-end, privacy-first AI agent designed to perform complex data analysis entirely offline. By leveraging the **Qwen-2.5-Coder-3B** model and **Intel IPEX-LLM**, this system can write and execute Python code natively on Intel hardware to provide direct mathematical insights from CSV datasets.



## 🚀 Key Features
* **100% Offline Inference:** No data ever leaves your machine, ensuring absolute privacy for sensitive datasets.
* **Hardware Accelerated:** Specifically optimized for Intel Arc GPUs and CPUs using the **Intel Extension for PyTorch (IPEX)**.
* **Autonomous Execution:** Unlike basic chatbots, this system parses its own generated code and runs it in a local sandbox to give you the actual result.
* **Fine-Tuned Performance:** Includes custom LoRA adapters to ensure the AI follows strict analytical formatting.

## 🏗️ Technical Architecture
The system operates on a four-layer architecture designed for low-latency local execution:
1.  **Frontend:** Streamlit-based web dashboard for file handling and query input.
2.  **Reasoning Engine:** Qwen-2.5-Coder model with a custom runtime monkey-patch to fix positional embedding stability.
3.  **Intel XPU Bridge:** IPEX translation layer routing BF16 tensor math to the Intel GPU.
4.  **Action Sandbox:** A secure Python environment using `exec()` and `stdout` redirection to capture analytical output.

## 🛠️ Prerequisites & Installation

### 1. Hardware Requirements
* **Processor:** Intel Core i5 or higher.
* **GPU:** Intel Arc Graphics or integrated Iris Xe (Recommended).
* **RAM:** 16GB minimum (for Native 16-bit inference).

### 2. Environment Setup
Create a virtual environment and install the required dependencies:
```bash
# Create environment
python -m venv genai
source genai/bin/activate  # On Windows: genai\Scripts\activate

# Install Intel-optimized libraries
pip install torch==2.3.1+xpu torchvision==0.18.1+xpu torchaudio==2.3.1+xpu --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
pip install intel-extension-for-pytorch==2.3.110+xpu
pip install ipex-llm[xpu] streamlit pandas transformers peft datasets
```

## 📖 Usage Guide

### Fine-Tuning (Optional)
If you wish to retrain the model on your specific dataset:
```bash
python finetune.py
```

### Launching the Analyst
Run the Streamlit application:
```bash
streamlit run main.py
```
1.  **Upload:** Drop your CSV file into the sidebar.
2.  **Query:** Ask a question (e.g., *"What is the correlation between height and weight?"*).
3.  **Result:** The AI will generate the Pandas code, execute it, and display the final answer in seconds.

## 🧪 Project Workflow


1.  **Schema Extraction:** The system reads CSV headers to provide context to the LLM.
2.  **Prompt Engineering:** The user query is merged with the schema.
3.  **Inference:** The Intel GPU calculates the response in BF16 precision.
4.  **Sandbox Execution:** The generated code runs locally, and results are captured via a standard output buffer.

## ⚖️ License
This project is licensed under the MIT License - see the LICENSE file for details.

## 🎓 Acknowledgments
* Developed as part of the AIML Engineering specialization.
* Optimized using **Intel IPEX-LLM** frameworks.
* Base model provided by the **Qwen** team (Alibaba Cloud).