# Mafia Multi-Agent Simulation (LLM-Powered)

This project simulates a game of Mafia (also known as Werewolf) using a multi-agent architecture powered by Large Language Models (LLMs). It features two distinct implementations:

1.  **Local Version (`mafia_simulation.py`)**: Designed to run on your local machine using **Ollama** and a local ChromaDB instance.
2.  **Cloud Version (`mafia_simulation.ipynb`)**: Designed for **Google Colab**, utilizing Hugging Face Transformers and 4-bit quantization for efficiency.

## 📂 Project Structure

```text
.
├── mafia_simulation.py     # Main Python script for Local (Ollama) execution
├── mafia_simulation.ipynb  # Jupyter Notebook for Google Colab execution
├── System_Prompt.md        # The core system instruction injected into every prompt
├── requirements.txt        # Python dependencies
├── agents/                 # Directory containing individual agent definitions
│   ├── Alex.md
│   ├── Bea.md
│   └── ... (other agents)
└── chroma_db_mafia/        # Local ChromaDB storage (generated at runtime)
```

## 🧠 Technical Architecture

### 1. "Single Brain, Multiple Personas"
Instead of loading distinct models for every agent (which would exhaust VRAM), this simulation uses **one** shared LLM instance.
*   **Local:** Uses `Ollama` (default: `gemma2:9b`).
*   **Colab:** Uses `Meta-Llama-3.1-8B-Instruct` or `Qwen2.5-7B` via `bitsandbytes`.

**Key Features:**
*   **Stateless Agents:** The model does not retain state between calls.
*   **Context Injection:** For every turn, the `GameEngine` constructs a specific prompt containing the Agent's Identity, Private Memory (RAG), and Public Game Log.

### 2. Memory System (RAG)
We use `ChromaDB` with `sentence-transformers/all-MiniLM-L6-v2` embeddings to manage state.
*   **Public Memory:** Events seen by everyone (chat logs, deaths).
*   **Private Memory:** Internal monologues, role secrets, and night actions.

## 🚀 How to Run

### Option 1: Local Execution (Recommended)
**Prerequisites:**
1.  **Install Ollama:** [Download here](https://ollama.com/).
2.  **Pull the Model:**
    ```bash
    ollama pull gemma2:9b
    ```
    *(Note: You can change the model in `mafia_simulation.py` variable `MODEL_ID`)*
3.  **Install Python Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

**Run the Simulation:**
```bash
python mafia_simulation.py
```

### Option 2: Google Colab
1.  **Upload Files:** Upload `mafia_simulation.ipynb`, `System_Prompt.md`, and the **entire** `agents/` folder to the content root of your Colab instance.
2.  **Runtime:** Change Runtime type to **T4 GPU**.
3.  **Install Dependencies:** Run the first cell to install `torch`, `transformers`, `langchain`, `chromadb`, etc.
4.  **Execute:** Run all cells. The `GameEngine` will start the loop automatically.

## ⚙️ How It Works

### Game Loop (`GameEngine`)
The simulation runs in a loop of **Days** until a win condition is met (Town Win, Mafia Win, or Serial Killer Win).

1.  **Day Phase (Discussion):** Agents take turns speaking based on the public log. Max word counts prevent infinite loops.
2.  **Voting Phase:** Agents vote to eliminate a suspect. Self-voting is forbidden.
3.  **Night Phase (Hidden Actions):**
    *   **Mafia:** Discuss privately and vote on a target.
    *   **Doctor:** Heals one person.
    *   **Bodyguard:** Protects one person (sacrifices self if target is attacked).
    *   **Sheriff/Detective:** Investigates an agent's alignment.
    *   **Serial Killer:** Hunts a target.

## 🛠️ Customization
*   **Modify Agents:** Edit files in `agents/` to change names, personalities, or roles. The script dynamically loads whatever is in this folder.
*   **Modify System Prompt:** Edit `System_Prompt.md` to change the fundamental rules of behavior.