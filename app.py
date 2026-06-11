import streamlit as st
import pandas as pd
import plotly.express as px
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@st.cache_data
def load_data():
    df = pd.read_csv("deliveries_clean.csv")
    return df

def ask_ai(question, context):
    message = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "You are IPL expert. Answer: " + question + " Data: " + context + " Be fun with emojis! 3-4 sentences."}]
    )
    return message.choices[0].message.content

st.set_page_config(page_title="IPL AI Agent", page_icon="🏏", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%); }
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stMetricValue"] { color: #ff4b4b !important; font-size: 2.2rem !important; font-weight: 700 !important; }
.stButton button { background: linear-gradient(90deg, #ff4b4b, #ff8c00) !important; color: white !important; border: none !important; border-radius: 25px !important; padding: 10px 25px !important; font-weight: 600 !important; }
.stTextInput input { border-radius: 25px !important; border: 2px solid #ff4b4b !important; padding: 10px 20px !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🏏 IPL AI Agent")
st.markdown("##### Ask anything about IPL — powered by AI!")

df = load_data()

st.sidebar.markdown("## 📊 Quick Stats")
st.sidebar.metric("Total Deliveries", f"{len(df):,}")
st.sidebar.metric("Total Teams", df['batting_team'].nunique())
st.sidebar.metric("Total Overs", f"{len(df)//6:,}")

top_batsmen = df.groupby('batsman')['batsman_runs'].sum().nlargest(5).to_dict()
top_bowlers = df[df['player_dismissed'].notna()].groupby('bowler')['player_dismissed'].count().nlargest(5).to_dict()
team_runs = df.groupby('batting_team')['batsman_runs'].sum().nlargest(5).to_dict()
most_sixes = df[df['batsman_runs']==6].groupby('batsman')['batsman_runs'].count().nlargest(5).to_dict()
context = "Top batsmen: " + str(top_batsmen) + " Top bowlers: " + str(top_bowlers) + " Team runs: " + str(team_runs) + " Most sixes: " + str(most_sixes)

tab1, tab2, tab3 = st.tabs(["🤖 AI Chat", "📈 Analytics", "🏆 Top Players"])

with tab1:
    st.markdown("### Ask AI Anything About IPL!")
    col1, col2, col3 = st.columns(3)
    quick_q = None
    with col1:
        if st.button("🏏 Best batsman?"):
            quick_q = "Who is the best batsman in IPL?"
    with col2:
        if st.button("🎯 Best bowler?"):
            quick_q = "Who is the best bowler in IPL?"
    with col3:
        if st.button("🏆 Strongest team?"):
            quick_q = "Which is the strongest team in IPL?"
    question = st.text_input("Your Question:", value=quick_q if quick_q else "", placeholder="e.g. Who scored most sixes?")
    if st.button("🚀 Ask AI", type="primary"):
        if question:
            with st.spinner("🏏 AI analyzing IPL data..."):
                answer = ask_ai(question, context)
            st.success("🤖 AI Response:")
            st.markdown(f"**{answer}**")
        else:
            st.warning("Please enter a question!")

with tab2:
    st.markdown("### 📈 IPL Analytics")
    col1, col2 = st.columns(2)
    with col1:
        team_df = df.groupby('batting_team')['batsman_runs'].sum().reset_index()
        team_df.columns = ['Team', 'Total Runs']
        fig1 = px.bar(team_df.sort_values('Total Runs', ascending=False), x='Team', y='Total Runs', title='🏏 Total Runs by Team', color='Total Runs', color_continuous_scale='Reds', template='plotly_dark')
        fig1.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        top_bat = df.groupby('batsman')['batsman_runs'].sum().nlargest(10).reset_index()
        top_bat.columns = ['Player', 'Runs']
        fig2 = px.bar(top_bat, x='Runs', y='Player', orientation='h', title='🏆 Top 10 Run Scorers', color='Runs', color_continuous_scale='Blues', template='plotly_dark')
        st.plotly_chart(fig2, use_container_width=True)
    col3, col4 = st.columns(2)
    with col3:
        sixes_df = df[df['batsman_runs']==6].groupby('batting_team')['batsman_runs'].count().reset_index()
        sixes_df.columns = ['Team', 'Sixes']
        fig3 = px.pie(sixes_df, values='Sixes', names='Team', title='💥 Sixes by Team', template='plotly_dark', color_discrete_sequence=px.colors.sequential.Reds_r)
        st.plotly_chart(fig3, use_container_width=True)
    with col4:
        over_runs = df.groupby('over')['batsman_runs'].mean().reset_index()
        over_runs.columns = ['Over', 'Avg Runs']
        fig4 = px.line(over_runs, x='Over', y='Avg Runs', title='📊 Avg Runs Per Over', template='plotly_dark', color_discrete_sequence=['#ff4b4b'])
        st.plotly_chart(fig4, use_container_width=True)

with tab3:
    st.markdown("### 🏆 Top Players")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🏏 Top Batsmen")
        top_bat = df.groupby('batsman')['batsman_runs'].agg(['sum','count']).reset_index()
        top_bat.columns = ['Player', 'Total Runs', 'Balls']
        top_bat['Strike Rate'] = (top_bat['Total Runs']/top_bat['Balls']*100).round(2)
        st.dataframe(top_bat.sort_values('Total Runs', ascending=False).head(10).reset_index(drop=True), use_container_width=True)
    with col2:
        st.markdown("#### 🎯 Top Bowlers")
        top_bowl = df[df['player_dismissed'].notna()].groupby('bowler')['player_dismissed'].count().reset_index()
        top_bowl.columns = ['Player', 'Wickets']
        st.dataframe(top_bowl.sort_values('Wickets', ascending=False).head(10).reset_index(drop=True), use_container_width=True)
