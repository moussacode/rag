# rag.py

from search import search_documents
from chat import generate_answer

history = []



print("Assistant RAG prêt !")
print("Tapez 'exit' ou 'quit' pour quitter.\n")


while True:

    question = input("Votre question : ")

    if question.lower() in ["exit", "quit", "q"]:
        print("Assistant arrêté.")
        break

    if not question.strip():
        print("Veuillez entrer une question.\n")
        continue

    try:
        context = search_documents(question)
        answer = generate_answer(question, context,history)
        history.append(
            {
                "role": "user",
                "content": question
            }
        )

        history.append(
            {
                "role": "assistant",
                "content": answer
            }
        )
    except Exception as e:
        print(f"\nUne erreur est survenue : {e}\n")
        continue

    print("\nAssistant :", answer)
    print("-" * 50)