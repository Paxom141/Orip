import streamlit as st
from openai import OpenAI

# Настраиваем метаданные веб-страницы в браузере
st.set_page_config(page_title="MLOps GenAI Chatbot", page_icon="🤖")

# Выводим визуальный заголовок на холст страницы
st.title("🤖 Локальный ИИ-Ассистент инженерной команды")

# Конфигурируем Session State для удержания контекста диалога
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отрисовываем все исторические сообщения из хранилища сессии
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        # Отрисовываем текст сообщения с поддержкой разметки Markdown
        st.markdown(message["content"])
