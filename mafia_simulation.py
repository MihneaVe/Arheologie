"Mafia Game Multi-Agent Simulation (Local Ollama Version)

This script simulates a game of Mafia using a multi-agent architecture powered by a local LLM via Ollama.
It manages the game loop, agent interactions, voting, and night actions.

Prerequisites:
- Ollama running (`ollama serve`)
- Model pulled (`ollama pull gemma2:9b` or configured model)
- Python packages: `langchain`, `langchain-community`, `chromadb`, `sentence-transformers`, `langchain-huggingface`
"

import os
import glob
import random
import chromadb
import chromadb.config
from typing import List, Dict
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Disable ChromaDB Telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"

MODEL_ID = "gemma2:9b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_DIR = "./chroma_db_mafia"
SYSTEM_PROMPT_FILE = "System_Prompt.md"

DEFAULT_SYSTEM_PROMPT = """You are an AI participant in a game of Mafia.
Your goal is to win with your team.
- If you are Mafia: Deceive others, eliminate villagers at night, and avoid suspicion.
- If you are Villager/Doctor/Detective: Find the Mafia, protect the innocent, and vote out suspects.
Act according to your persona and role. Be concise."""

# ==============================================================================
# INITIALIZATION
# ==============================================================================

def initialize_system_prompt():
    """Ensures the system prompt file exists and returns its content."""
    if not os.path.exists(SYSTEM_PROMPT_FILE):
        print(f"Creating default {SYSTEM_PROMPT_FILE}...")
        with open(SYSTEM_PROMPT_FILE, "w", encoding="utf-8") as f:
            f.write(DEFAULT_SYSTEM_PROMPT)

    with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()

SYSTEM_INSTRUCTION = initialize_system_prompt()

print(f"Initializing Ollama with model: {MODEL_ID}...")
llm = Ollama(model=MODEL_ID)

print(f"Initializing Embeddings ({EMBEDDING_MODEL})...")
embedding_func = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

class ChromaDBEmbeddingAdapter:
    """Wrapper to make LangChain embeddings compatible with ChromaDB."""
    def __init__(self, ef):
        self.ef = ef

    def __call__(self, input: List[str]) -> List[List[float]]:
        return self.ef.embed_documents(input)

chroma_client = chromadb.PersistentClient(path=DB_DIR, settings=chromadb.config.Settings(anonymized_telemetry=False))

# Reset collection for a fresh game
try:
    chroma_client.delete_collection(name="mafia_memories")
    print("Previous memory collection cleared.")
except ValueError:
    pass  # Collection didn't exist

memory_collection = chroma_client.get_or_create_collection(
    name="mafia_memories",
    embedding_function=ChromaDBEmbeddingAdapter(embedding_func)
)

# ==============================================================================
# CLASSES
# ==============================================================================

class Agent:
    """Represents a single player in the game with memory and personality."""
    def __init__(self, name: str, role: str, personality: str):
        self.name = name
        self.role = role
        self.personality = personality
        self.is_alive = True
        self.turn_count = 0
        self.investigation_history = []
    
    def retrieve_memory(self, query: str, k: int = 3) -> str:
        """Retrieves relevant private memories and public events from the vector DB."""
        results = memory_collection.query(
            query_texts=[query],
            n_results=k,
            where={"$": {"or": [{"agent": self.name}, {"type": "public_event"}]}}
        )
        if results['documents'] and results['documents'][0]:
            return "\n".join(results['documents'][0])
        return "No relevant memories."

    def save_memory(self, content: str, privacy: str = "private"):
        """Saves a thought, action, or event to the vector DB."""
        meta = {"agent": self.name, "role": self.role, "type": privacy}
        # Unique ID generation based on current collection size
        unique_id = f"{self.name}_{len(memory_collection.get()['ids']) + random.randint(0, 10000)}"
        memory_collection.add(
            documents=[content],
            metadatas=[meta],
            ids=[unique_id]
        )

    def generate_response(self, context: str, phase: str, instructions: str) -> str:
        """Constructs the prompt and calls the LLM to generate a response."""
        template = f"""
        [System]: {SYSTEM_INSTRUCTION}
        
        [Identity]:
        Name: {self.name}
        Role: {self.role}
        Personality: {self.personality}
        
        [Context/Memories]:
        {self.retrieve_memory(context)}
        
        [Current Situation]:
        {context}
        
        [Instructions]:
        {instructions}
        
        [Your Response]:
        """
        response = llm.invoke(template)
        return response.strip()

class GameEngine:
    """Manages the game flow, phases, and rules."""
    def __init__(self):
        self.agents: List[Agent] = []
        self.day_log: List[str] = []
        self.global_word_count = 0
        self.day_number = 1
        
    def setup_game(self):
        """Initializes agents from files or default configuration."""
        agent_files = glob.glob("agents/*.md")
        
        if agent_files:
            print(f"Found {len(agent_files)} agent files. Loading configuration...")
            self.agents = []
            for file_path in agent_files:
                name = os.path.basename(file_path).replace(".md", "")
                data = {}
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if "=" in line:
                                key, value = line.split("=", 1)
                                data[key.strip().lower()] = value.strip()
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")
                    continue

                role = data.get("role", "Villager")
                personality = data.get("personality", "Standard")
                objective = data.get("objective and abilities", "")
                
                agent = Agent(name, role, personality)
                self.agents.append(agent)
                agent.save_memory(f"I am {agent.name}. My secret role is {agent.role}. {objective}", privacy="private")
            
            print(f"Game Initialized with {len(self.agents)} agents from files.")
        else:
            print("No agent files found. Using default random configuration.")
            roles_distribution = ["Mafia", "Mafia", "Doctor", "Detective", "Villager", "Villager", "Villager", "Villager"]
            names = ["Alex", "Bea", "Charlie", "Diana", "Evan", "Fiona", "George", "Hannah"]
            personalities = [
                "Aggressive and loud", "Calculated and quiet", "Helpful but naive", "Suspicious of everyone",
                "Joking and relaxed", "Serious and analytical", "Follower, agrees with majority", "Chaotic and unpredictable"
            ]
            random.shuffle(roles_distribution)
            
            for i in range(8):
                agent = Agent(names[i], roles_distribution[i], personalities[i])
                self.agents.append(agent)
                agent.save_memory(f"I am {agent.name}. My secret role is {agent.role}. I must win.", privacy="private")
            
            print(f"Game Initialized with {len(self.agents)} agents.")

    def log_public_event(self, event: str):
        """Logs an event to the public record and memory."""
        self.day_log.append(event)
        print(event)
        unique_id = f"public_{len(memory_collection.get()['ids']) + random.randint(0, 10000)}"
        memory_collection.add(
            documents=[event],
            metadatas=[{"agent": "ALL", "type": "public_event"}],
            ids=[unique_id]
        )

    def run_day_phase(self):
        """Executes the discussion phase of the day."""
        print(f"\n=== DAY {self.day_number} START ===")
        self.global_word_count = 0
        active_agents = [a for a in self.agents if a.is_alive]
        
        for a in active_agents:
            a.turn_count = 0
            
        discussion_active = True
        while discussion_active:
            made_move = False
            for agent in active_agents:
                if agent.turn_count >= 3:
                    continue
                if self.global_word_count > 1500:
                    print("\n!!! GLOBAL WORD LIMIT REACHED. ENDING DAY. !!!")
                    discussion_active = False
                    break
                
                recent_log = "\n".join(self.day_log[-5:])
                alive_names = [a.name for a in active_agents]
                
                day_context = f"It is Day {self.day_number}. Alive players: {alive_names}."
                if self.day_number == 1:
                    day_context += " No one has died yet. The game has just started."
                
                instruction = f"{day_context} Comment on the situation or accuse someone. Keep response under 100 words. Output strictly text."
                
                response = agent.generate_response(recent_log, "Day", instruction)
                
                words = len(response.split())
                self.global_word_count += words
                agent.turn_count += 1
                made_move = True
                
                log_entry = f"[{agent.name}]: {response} ({words} words)"
                self.log_public_event(log_entry)
            
            if not made_move:
                discussion_active = False

    def run_voting_phase(self):
        """Executes the voting phase."""
        print(f"\n=== VOTING PHASE DAY {self.day_number} ===")
        votes = {}
        active_agents = [a for a in self.agents if a.is_alive]
        
        for agent in active_agents:
            instruction = f"It is Day {self.day_number}. Vote for one person (other than yourself) to eliminate based on the discussion. Format: 'Vote: [Name]'. Available: {[a.name for a in active_agents]}.".replace("'", "'"")
            response = agent.generate_response("\n".join(self.day_log[-10:]), "Vote", instruction)
            
            target = None
            for candidate in active_agents:
                if candidate.name in response:
                    target = candidate.name
                    break
            
            if target:
                if target == agent.name:
                    print(f"[{agent.name}] attempted to vote for themselves. Vote INVALIDATED.")
                    self.log_public_event(f"{agent.name} cast an invalid vote (Self-Voting forbidden).")
                else:
                    votes[target] = votes.get(target, 0) + 1
                    self.log_public_event(f"{agent.name} voted for {target}.")
                    agent.save_memory(f"I voted for {target} because {response}", "private")
            else:
                self.log_public_event(f"{agent.name} abstained.")

        if votes:
            eliminated_name = max(votes, key=votes.get)
            vote_count = votes[eliminated_name]
            threshold = len(active_agents) // 2 + 1
            
            if vote_count >= threshold:
                print(f"\nThe town has decided to eliminate {eliminated_name} ({vote_count}/{len(active_agents)} votes).")
                for a in self.agents:
                    if a.name == eliminated_name:
                        a.is_alive = False
                        self.log_public_event(f"PLAYER ELIMINATED: {eliminated_name} was {a.role}.")
                        break
            else:
                self.log_public_event(f"Voting Result: {eliminated_name} received {vote_count} votes, but majority ({threshold}) was not reached. No one eliminated.")
        else:
            print("No votes cast. No one eliminated.")

    def run_night_phase(self):
        """Executes the night actions for special roles."""
        print(f"\n=== NIGHT {self.day_number} ===")
        active_agents = [a for a in self.agents if a.is_alive]
        
        # 1. MAFIA ACTION
        mafia_team = [a for a in active_agents if a.role == "Mafia"]
        mafia_target = None
        
        if mafia_team:
            print("--- Mafia Round ---")
            mafia_chat_log = []
            alive_teammates = [a.name for a in mafia_team]
            teammates_str = ", ".join(alive_teammates)
            
            # Discussion
            print("(Mafia are discussing secretly...)")
            for agent in mafia_team:
                context = f"Night has fallen. You are the Mafia. Your Alive Teammates: {teammates_str}. Active players: {[a.name for a in active_agents]}.")
                if mafia_chat_log:
                    context += f"\nMafia Chat so far:\n" + "\n".join(mafia_chat_log)
                
                instruction = f"Discuss who to eliminate. You must kill a Villager or Enemy. Discuss with your ALIVE teammates ({teammates_str}). Keep it under 50 words."
                
                response = agent.generate_response(context, "Night", instruction)
                mafia_chat_log.append(f"[{agent.name}]: {response}")
                print(f"[{agent.name}] (Mafia Chat): {response}")
                agent.save_memory(f"Night {self.day_number} Mafia Chat: {response}", "private")
            
            # Voting
            print("(Mafia are voting...)")
            votes = {}
            for agent in mafia_team:
                context = f"Night has fallen. Teammates: {teammates_str}.\nChat Summary:\n" + "\n".join(mafia_chat_log)
                instruction = f"Final decision. Vote for a target to eliminate. Output ONLY: 'Target: [Name]'. Do not vote for {teammates_str}. "
                response = agent.generate_response(context, "Night", instruction)
                
                target = None
                for p in active_agents:
                    if p.name in response and p.name not in alive_teammates:
                        target = p.name
                        break
                
                if target:
                    votes[target] = votes.get(target, 0) + 1
                    print(f"[{agent.name}] voted to kill: {target}")

            if votes:
                mafia_target = max(votes, key=votes.get)
                print(f">> MAFIA TARGET LOCKED: {mafia_target}")
            else:
                print(">> MAFIA FAILED TO AGREE. No kill.")
        
        # 2. DOCTOR ACTION
        doctor = next((a for a in active_agents if a.role == "Doctor"), None)
        saved_target = None
        if doctor:
            print("--- Doctor Round ---")
            instruction = "Select someone to save. Format: 'Save: [Name]'."
            resp = doctor.generate_response(f"Players: {[a.name for a in active_agents]}", "Night", instruction)
            for p in active_agents:
                if p.name in resp:
                    saved_target = p.name
                    break
            print(f"[{doctor.name}] (Doctor) thought: {resp} | Saving: {saved_target}")
            doctor.save_memory(f"I tried to save {saved_target}. Reason: {resp}", "private")

        # 3. BODYGUARD ACTION
        bodyguard = next((a for a in active_agents if a.role == "Bodyguard"), None)
        guarded_target = None
        if bodyguard:
            print("--- Bodyguard Round ---")
            instruction = "Select someone to protect. If they are attacked, you may die fighting the attacker. Format: 'Protect: [Name]'."
            resp = bodyguard.generate_response(f"Players: {[a.name for a in active_agents]}", "Night", instruction)
            for p in active_agents:
                if p.name in resp and p.name != bodyguard.name:
                    guarded_target = p.name
                    break
            print(f"[{bodyguard.name}] (Bodyguard) thought: {resp} | Protecting: {guarded_target}")
            bodyguard.save_memory(f"I protected {guarded_target}. Reason: {resp}", "private")

        # 4. SERIAL KILLER ACTION
        serial_killer = next((a for a in active_agents if a.role == "Serial Killer"), None)
        sk_target = None
        if serial_killer:
            print("--- Serial Killer Round ---")
            instruction = "Select someone to kill. You are the Serial Killer. Format: 'Kill: [Name]'."
            resp = serial_killer.generate_response(f"Players: {[a.name for a in active_agents]}", "Night", instruction)
            for p in active_agents:
                if p.name in resp and p.name != serial_killer.name:
                    sk_target = p.name
                    break
            print(f"[{serial_killer.name}] (Serial Killer) thought: {resp} | Targeting: {sk_target}")
            serial_killer.save_memory(f"I targeted {sk_target}. Reason: {resp}", "private")

        # 5. DETECTIVE ACTION
        detective = next((a for a in active_agents if a.role == "Detective"), None)
        if detective:
            print("--- Detective Round ---")
            instruction = f"Investigate someone. You cannot check the same person twice. Already checked: {detective.investigation_history}. Format: 'Check: [Name]'."
            resp = detective.generate_response(f"Players: {[a.name for a in active_agents]}", "Night", instruction)
            check_target = None
            for p in active_agents:
                if p.name in resp and p.name != detective.name:
                    check_target = p.name
                    break
            
            if check_target and check_target in detective.investigation_history:
                 print(f"[{detective.name}] attempted to investigate {check_target} again. INVALID.")
                 check_target = None
            
            result = "Unknown"
            if check_target:
                detective.investigation_history.append(check_target)
                target_obj = next((a for a in self.agents if a.name == check_target), None)
                if target_obj:
                    if target_obj.role == "Mafia":
                        result = "MAFIA"
                    elif target_obj.role == "Serial Killer":
                        result = "NEUTRAL"
                    else:
                        result = "TOWN"
            
            print(f"[{detective.name}] (Detective) Investigated {check_target}. Result: {result}")
            detective.save_memory(f"I checked {check_target} and found they are {result}.", "private")

        # RESOLVE NIGHT
        print("\n--- Night Resolution ---")
        casualties = []

        def process_kill(target_name, attacker_role):
            if not target_name:
                return
            
            if target_name == saved_target:
                self.log_public_event(f"Someone attacked {target_name}, but they were healed by the Doctor!")
                return
            
            if target_name == guarded_target:
                if bodyguard and bodyguard.is_alive:
                    self.log_public_event(f"The Bodyguard died protecting {target_name} from the {attacker_role}!")
                    casualties.append(bodyguard.name)
                    return
            
            casualties.append(target_name)
            self.log_public_event(f"Tragedy! {target_name} was found dead (Killed by {attacker_role}).")

        if mafia_target:
            process_kill(mafia_target, "Mafia")

        if sk_target:
            process_kill(sk_target, "Serial Killer")

        casualties = list(set(casualties))
        for name in casualties:
            for a in self.agents:
                if a.name == name and a.is_alive:
                    a.is_alive = False
                    self.log_public_event(f"PLAYER ELIMINATED: {name} was {a.role}.")
                    
        if not casualties and not (mafia_target == saved_target or sk_target == saved_target):
             self.log_public_event("Peaceful night. No one died.")
             
        self.day_number += 1

    def run_game_loop(self, max_days=3):
        """Main game loop."""
        self.setup_game()
        while self.day_number <= max_days:
            active = [a for a in self.agents if a.is_alive]
            mafia_count = len([a for a in active if a.role == "Mafia"])
            sk_count = len([a for a in active if a.role == "Serial Killer"])
            town_count = len([a for a in active if a.role not in ["Mafia", "Serial Killer"]])
            
            if mafia_count == 0 and sk_count == 0:
                print("\n\n*** TOWN WINS! All criminals eliminated. ***")
                break
            
            if mafia_count >= (town_count + sk_count) and sk_count == 0:
                print("\n\n*** MAFIA WINS! They have taken over the town. ***")
                break
                
            if sk_count >= 1 and (mafia_count + town_count) <= 1:
                print("\n\n*** SERIAL KILLER WINS! Everyone else is dead. ***")
                break

            self.run_day_phase()
            self.run_voting_phase()
            
            active = [a for a in self.agents if a.is_alive]
            mafia_count = len([a for a in active if a.role == "Mafia"])
            sk_count = len([a for a in active if a.role == "Serial Killer"])
            town_count = len([a for a in active if a.role not in ["Mafia", "Serial Killer"]])
            
            if mafia_count == 0 and sk_count == 0:
                print("\n\n*** TOWN WINS! ***")
                break
            if mafia_count >= (town_count + sk_count) and sk_count == 0:
                print("\n\n*** MAFIA WINS! ***")
                break
            if sk_count >= 1 and (mafia_count + town_count) <= 1:
                print("\n\n*** SERIAL KILLER WINS! ***")
                break
                
            self.run_night_phase()

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    game = GameEngine()
    game.run_game_loop(max_days=5)
