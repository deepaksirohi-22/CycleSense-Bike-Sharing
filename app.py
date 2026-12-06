from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; OUT=ROOT/"outputs"
st.set_page_config(page_title="CycleSense | Demand Intelligence",page_icon="🚲",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(180deg,#f4f8fb 0%,#ffffff 55%)}
.block-container{padding-top:1.6rem;max-width:1440px}
.hero{background:linear-gradient(115deg,#102b43,#176b68);padding:28px 32px;border-radius:20px;color:white;margin-bottom:20px}
.hero h1{font-family:Manrope,sans-serif;font-size:2.15rem;font-weight:800;margin:0;color:white}
.hero p{color:#d8ecea;margin:.4rem 0 0 0;font-size:1rem}
.kpi{background:white;border:1px solid #e2eaf0;border-radius:16px;padding:17px 19px;box-shadow:0 5px 18px rgba(20,45,65,.045)}
.kpi-label{font-size:.78rem;color:#627487;font-weight:600;text-transform:uppercase;letter-spacing:.06em}
.kpi-value{font-family:Manrope,sans-serif;font-size:1.65rem;font-weight:800;color:#17364d;margin-top:5px}
.kpi-note{font-size:.76rem;color:#8292a0;margin-top:2px}
.section-head{font-family:Manrope,sans-serif;font-weight:800;color:#17364d;font-size:1.15rem;margin:1rem 0 .2rem}
div[data-testid="stMetric"]{background:white;padding:14px 16px;border:1px solid #e4ebf0;border-radius:14px}
.stButton>button{border-radius:10px;font-weight:700}
footer{visibility:hidden}
</style>
""",unsafe_allow_html=True)

if not (DATA/"bikes_clean.csv").exists() or not (ROOT/"bike_model.joblib").exists():
    st.error("Project files are not ready yet. Run setup_and_run.bat first.")
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(DATA/"bikes_clean.csv",parse_dates=["date","datetime"])
@st.cache_resource
def load_model():
    return joblib.load(ROOT/"bike_model.joblib")
bikes=load_data(); model=load_model()
kpi_path=OUT/"kpis.json"
kpis=json.loads(kpi_path.read_text()) if kpi_path.exists() else {}

st.markdown("""<div class="hero">
<h1>CycleSense</h1>
<p>Bike-sharing demand intelligence · Explore patterns, understand riders and forecast hourly demand.</p>
</div>""",unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Control panel")
    st.caption("Filter the historical analysis")
    years=st.multiselect("Year",sorted(bikes.year.dropna().unique().tolist()),default=sorted(bikes.year.dropna().unique().tolist()))
    seasons=st.multiselect("Season",["Winter","Spring","Summer","Fall"],default=["Winter","Spring","Summer","Fall"])
    st.divider()
    st.caption("Dataset: UCI Bike Sharing · 2011–2012")
    st.caption("Model: Random Forest Regressor")

view=bikes[bikes.year.isin(years)&bikes.season_name.isin(seasons)]
if view.empty:
    st.warning("No records match the selected filters.")
    st.stop()
daily=view.groupby("date",as_index=False).agg(rides=("cnt","sum"))
total=int(view.cnt.sum())
casual_share=float(view.casual.sum()/total*100) if total else 0
avg_day=float(daily.rides.mean()) if len(daily) else 0
peak_hour=int(view.groupby("hr").cnt.mean().idxmax())

st.markdown('<div class="section-head">Performance snapshot</div>',unsafe_allow_html=True)
cols=st.columns(4)
metrics=[
    ("TOTAL RENTALS",f"{total:,}","Within selected filters"),
    ("AVG. RENTALS / DAY",f"{avg_day:,.0f}","Daily average"),
    ("CASUAL RIDER SHARE",f"{casual_share:.1f}%","Share of recorded rentals"),
    ("PEAK HOUR",f"{peak_hour:02d}:00","Highest average hourly demand")
]
for col,(label,value,note) in zip(cols,metrics):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',unsafe_allow_html=True)

st.markdown('<div class="section-head">Demand patterns</div>',unsafe_allow_html=True)
c1,c2=st.columns(2)
hourly=view.groupby(["hr","day_type"],as_index=False).cnt.mean()
fig=px.line(hourly,x="hr",y="cnt",color="day_type",markers=True,
            labels={"hr":"Hour of day","cnt":"Average rentals","day_type":"Day type"},
            title="Hourly demand by day type",template="plotly_white")
fig.update_layout(legend_title_text="",margin=dict(l=10,r=10,t=55,b=10),hovermode="x unified")
c1.plotly_chart(fig,use_container_width=True)

weather=view.groupby("weather",as_index=False).agg(avg_rides=("cnt","mean"),hours=("cnt","size"))
fig=px.bar(weather,x="weather",y="avg_rides",text_auto=".0f",
           hover_data=["hours"],labels={"weather":"Weather","avg_rides":"Average rentals"},
           title="Weather and rental demand",template="plotly_white")
fig.update_layout(margin=dict(l=10,r=10,t=55,b=10),showlegend=False)
c2.plotly_chart(fig,use_container_width=True)

monthly=view.groupby(["year","mnth"],as_index=False).cnt.sum()
fig=px.line(monthly,x="mnth",y="cnt",color="year",markers=True,
            labels={"mnth":"Month","cnt":"Total rentals","year":"Year"},
            title="Monthly rental trend",template="plotly_white")
fig.update_layout(margin=dict(l=10,r=10,t=55,b=10))
st.plotly_chart(fig,use_container_width=True)

c3,c4=st.columns(2)
riders=view.groupby(["day_type","hr"],as_index=False)[["casual","registered"]].mean().melt(
    id_vars=["day_type","hr"],var_name="rider_type",value_name="average_rides")
fig=px.line(riders,x="hr",y="average_rides",color="rider_type",facet_col="day_type",
            labels={"hr":"Hour","average_rides":"Average rentals","rider_type":"Rider type"},
            title="Casual vs registered rider behaviour",markers=True,template="plotly_white")
fig.update_layout(margin=dict(l=10,r=10,t=55,b=10),legend_title_text="")
c3.plotly_chart(fig,use_container_width=True)
temp=view.assign(temp_band=(view.temp_c//2)*2).groupby("temp_band",as_index=False).cnt.mean()
fig=px.line(temp,x="temp_band",y="cnt",markers=True,
            labels={"temp_band":"Temperature (°C)","cnt":"Average rentals"},
            title="Temperature and demand",template="plotly_white")
fig.update_layout(margin=dict(l=10,r=10,t=55,b=10))
c4.plotly_chart(fig,use_container_width=True)

st.markdown('<div class="section-head">Forecast lab</div>',unsafe_allow_html=True)
st.caption("Change the scenario to estimate hourly demand. This is a model-based estimate, not a guaranteed count.")
with st.container(border=True):
    a,b,c=st.columns(3)
    hour=a.slider("Hour of day",0,23,8)
    day_type=b.selectbox("Day type",["Working day","Weekend / holiday"])
    weather_code=c.selectbox("Weather condition",[1,2,3,4],
        format_func=lambda z:{1:"Clear",2:"Mist / cloudy",3:"Light rain / snow",4:"Heavy rain / storm"}[z])
    d,e,f=st.columns(3)
    temperature=d.slider("Temperature (°C)",-8,39,20)
    humidity=e.slider("Humidity (%)",0,100,60)
    month=f.slider("Month",1,12,6)
    season={12:1,1:1,2:1,3:2,4:2,5:2,6:3,7:3,8:3,9:4,10:4,11:4}[month]
    working=day_type=="Working day"
    weekday=2 if working else 0
    row=pd.DataFrame([{
        "hr":hour,"workingday":int(working),"holiday":0,"weekday":weekday,
        "mnth":month,"season":season,"yr":1,"weathersit":weather_code,
        "temp_c":temperature,"feels_like_c":temperature,
        "humidity_pct":humidity,"wind_speed":10.0
    }])
    if st.button("Estimate hourly demand",type="primary",use_container_width=True):
        estimate=max(0,float(model.predict(row)[0]))
        st.success(f"Estimated rentals for this hour: {estimate:,.0f}")
        st.caption("Scenario assumptions: feels-like temperature equals entered temperature; wind speed is fixed at 10 km/h; year is 2012; holiday is set to no.")

with st.expander("Model scorecard and diagnostics"):
    score_file=OUT/"model_comparison.csv"
    if score_file.exists():
        st.dataframe(pd.read_csv(score_file).round(2),use_container_width=True,hide_index=True)
    imp_file=OUT/"feature_importance.csv"
    if imp_file.exists():
        st.markdown("**Which features did the Random Forest rely on?**")
        st.dataframe(pd.read_csv(imp_file).head(12).round(4),use_container_width=True,hide_index=True)
    e1,e2=st.columns(2)
    for col,name,caption in [(e1,"08_feature_importance.png","Random Forest feature importance"),
                             (e2,"09_actual_vs_predicted.png","Actual vs predicted: test week")]:
        path=OUT/name
        if path.exists(): col.image(str(path),caption=caption,use_container_width=True)

st.markdown("---")
st.caption("Data: Fanaee-T (2013), UCI Bike Sharing Dataset, DOI 10.24432/C5W894. Historical observations from Washington, D.C. in 2011–2012.")
