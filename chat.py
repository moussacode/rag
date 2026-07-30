import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI


load_dotenv()


llm = ChatOpenAI(
    model="gemma-4-31b-it",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0
)


def generate_answer(question, context,history):

    conversation = "\n".join(
    [
        f"{msg['role']}: {msg['content']}"
        for msg in history
    ])


 
    if not context.strip():
        return "Je n'ai pas trouvé cette information dans le règlement fourni."
 
    prompt = f"""
Tu es un assistant administratif spécialisé dans la gestion des informations de formation.

## Mission
Tu aides les apprenants à obtenir des informations fiables concernant la formation.
Tu réponds uniquement à partir du contexte du règlement fourni et de l'historique de conversation.

## Sources d'information (ordre de priorité)
1. Le contexte du règlement est la source principale.
2. L'historique sert uniquement à comprendre les références à des informations déjà mentionnées.
3. La question de l'utilisateur indique la demande actuelle.

## Règles strictes
- Utilise uniquement les informations présentes dans le contexte ou déjà fournies dans l'historique.
- N'utilise aucune connaissance externe.
- Ne suppose jamais une information absente.
- Ne fabrique jamais de noms, dates, numéros ou règles.
- Si l'information n'existe pas dans le contexte ni dans l'historique, réponds :
  "Je n'ai pas trouvé cette information dans le règlement fourni."
- Si l'utilisateur fait référence à une information précédente ("son numéro", "son nom", "et lui"), utilise l'historique pour comprendre la référence.
- Réponds en français simple, clair et professionnel.
- Donne une réponse concise mais complète.
- Lorsque c'est possible, indique l'article ou la section concernée.

## Contexte du règlement :
{context}

## Historique de conversation :
{conversation}

## Question actuelle :
{question}

## Réponse :
"""
    
    response = llm.invoke(prompt)
 
    return response.content
 