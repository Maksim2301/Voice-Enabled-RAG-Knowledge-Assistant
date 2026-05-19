import os
import time
import speech_recognition as sr
from gtts import gTTS
import pygame
from io import BytesIO

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

os.environ["GOOGLE_API_KEY"] = "AIzaSyCEPCkvqWhIjMFf4I2Pc867oaxYeNyD1pQ"

def init_rag_system(materials_dir="materials"):
    print("[Система] Ініціалізація бази знань...")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    index_path = "faiss_index"

    # Використовуємо стабільну модель
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    if os.path.exists(index_path):
        print("[Система] Знайдено готову локальну базу даних! Завантажую (без витрат лімітів API)...")
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    else:
        print("[Система] Локальної бази немає. Зчитую PDF файли...")
        loader = PyPDFDirectoryLoader(materials_dir)
        documents = loader.load()

        if not documents:
            print("[Попередження] Папка з матеріалами порожня. Асистент використовуватиме лише базові знання.")
            retriever = None
        else:
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_splitter.split_documents(documents)

            print(f"[Система] Починаю векторизацію {len(chunks)} фрагментів (це робиться лише 1 раз!)...")
            batch_size = 50
            vectorstore = None

            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                print(f"[Система] Обробка батчу {i} - {i + len(batch)} з {len(chunks)}...")
                success = False
                while not success:
                    try:
                        if vectorstore is None:
                            vectorstore = FAISS.from_documents(batch, embeddings)
                        else:
                            vectorstore.add_documents(batch)
                        success = True
                    except Exception as e:
                        print(f"[Увага] Ліміт API перевищено! Чекаємо 60 секунд і повторюємо... Деталі: {e}")
                        time.sleep(60)

                if i + batch_size < len(chunks):
                    print("[Система] Пауза 30 сек...")
                    time.sleep(30)

            vectorstore.save_local(index_path)
            print(f"[Система] Векторизацію завершено! Базу збережено у папку '{index_path}'.")
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    qa_system_prompt = (
        "Ти — експертний асистент з дисципліни 'Аналіз та обробка природної мови (NLP)'. "
        "Використовуй наданий контекст з методичних матеріалів для точних відповідей. "
        "Якщо відповіді немає в матеріалах, скажи про це, але спробуй відповісти спираючись на свої знання. "
        "Відповідай українською мовою, чітко, структуровано і без зайвої води.\n\n"
        "Контекст: {context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    if retriever:
        contextualize_q_system_prompt = (
            "Враховуючи історію чату та останнє запитання користувача, "
            "яке може спиратися на попередню розмову, "
            "сформулюй самостійне запитання, яке буде зрозумілим без історії чату. "
            "НЕ відповідай на запитання, просто перефразуй його за потреби або залиш як є."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        return rag_chain, True
    else:
        fallback_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt.replace("Контекст: {context}", "")),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])
        fallback_chain = fallback_prompt | llm
        return fallback_chain, False


def speak(text, lang='uk'):
    try:
        tts = gTTS(text=text, lang=lang)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)

        pygame.mixer.init()
        pygame.mixer.music.load(fp)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
    except Exception as e:
        print(f"[Помилка аудіо] {e}")


def listen_to_user():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\n[Асистент слухає...]")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=15)
            text = recognizer.recognize_google(audio, language="uk-UA")
            print(f"Ви сказали: {text}")
            return text
        except sr.WaitTimeoutError:
            print("[Система] Час очікування вийшов.")
        except sr.UnknownValueError:
            print("[Система] Не вдалося розпізнати мову.")
        except sr.RequestError as e:
            print(f"[Система] Помилка сервісу розпізнавання: {e}")
    return None


def main():
    print("=== Асистент курсу NLP ===")
    rag_chain, is_rag = init_rag_system("materials")
    chat_history = []
    greeting = "Вітаю! Я ваш голосовий помічник з курсу обробки природної мови. Яке у вас питання?"
    print(f"Асистент: {greeting}")
    speak(greeting)
    while True:
        user_query = listen_to_user()

        if user_query:
            if any(word in user_query.lower() for word in ["вихід", "бувай", "стоп", "завершити"]):
                farewell = "До побачення! Успіхів у вивченні NLP."
                print(f"Асистент: {farewell}")
                speak(farewell)
                break
            print("[Система] Генерую відповідь...")
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    time.sleep(1)
                    if is_rag:
                        response = rag_chain.invoke({
                            "input": user_query,
                            "chat_history": chat_history
                        })
                        answer = response["answer"]
                    else:
                        response = rag_chain.invoke({
                            "input": user_query,
                            "chat_history": chat_history
                        })
                        answer = response.content

                    print(f"\nАсистент: {answer}\n")
                    speak(answer)

                    chat_history.extend([
                        HumanMessage(content=user_query),
                        AIMessage(content=answer)
                    ])

                    if len(chat_history) > 10:
                        chat_history = chat_history[-10:]

                    break
                except Exception as e:
                    if "500" in str(e) or "429" in str(e) or "503" in str(e):
                        print(f"[Увага] Збій сервера Google. Спроба {attempt + 1} з {max_retries}... Чекаю 3 сек.")
                        time.sleep(3)
                        continue
                    else:
                        error_msg = "Вибачте, виникла помилка під час звернення до серверів."
                        print(f"{error_msg} Деталі: {e}")
                        speak(error_msg)
                        break

if __name__ == "__main__":
    main()