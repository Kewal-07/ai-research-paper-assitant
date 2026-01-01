# cli.py
# NEW
from orchestrator.agent_v3 import handle_command


def main():
    print("AI Research Paper Assistant (Phase 2.5)")
    print("Type 'list' to see indexed papers, or 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        if not user_input:
            continue

        response = handle_command(user_input)
        print("\nAssistant:\n", response, "\n")

if __name__ == "__main__":
    main()