import streamlit as st
from openai import OpenAI

# Инициализируем универсальный клиент OpenAI для локального инференса
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama_local_secret",
)

# Настраиваем метаданные веб-страницы в браузере
st.set_page_config(page_title="MLOps GenAI Chatbot", page_icon="🤖")

# Выводим визуальный заголовок на холст страницы
st.title("🤖 Локальный ИИ-Ассистент инженерной команды")

# Инициализируем Session State для удержания контекста диалога
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отрисовываем все исторические сообщения из хранилища сессии
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        # Отрисовываем текст сообщения с поддержкой разметки Markdown
        st.markdown(message["content"])

# Контур перехвата и обработки нового сообщения от пользователя
if prompt := st.chat_input("Введите ваш запрос для ИИ-ассистента..."):
    # 1. Мгновенно отображаем новое сообщение пользователя на экране
    with st.chat_message("user"):
        st.markdown(prompt)
    # 2. Сохраняем вопрос пользователя в персистентную память сессии
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 3. Инициализируем контур отображения ответа языковой модели
    with st.chat_message("assistant"):
        # Запускаем генератор запроса к локальному API с флагом потоковой передачи
        stream = client.chat.completions.create(
            model="mlops-bot",
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ],
            stream=True,  # Активируем контур Streaming через Server-Sent Events
        )
        # Передаем итератор потока во встроенный визуализатор живой печати текста
        response_text = st.write_stream(stream)
    # 4. Сохраняем полный сгенерированный текст ответа в историю сессии
    st.session_state.messages.append({"role": "assistant", "content": response_text})
