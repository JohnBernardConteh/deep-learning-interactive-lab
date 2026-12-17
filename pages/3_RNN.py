from core import *
title("03   /   RNN","Monthly sunspot forecast")
m=meta("rnn")
df=csv("sunspots_data")
s=df.set_index(pd.to_datetime(df["Month"]))[m["column"]].sort_index()
n=m["steps"]
end=st.select_slider("Last observed month",options=list(s.index[n-1:]),value=s.index[-1],format_func=lambda t:t.strftime("%b %Y"))
window=s.loc[:end].tail(n)
target=end+pd.DateOffset(months=1)
model,scaler=load("rnn")
x=scaler.transform(window.to_numpy().reshape(-1,1))
y=scaler.inverse_transform(model(x[None,...],training=False).numpy()).item()
a,b=st.columns(2)
a.metric("Forecast · "+target.strftime("%b %Y"),f"{y:.1f}")
b.metric("Observed",f"{s[target]:.1f}" if target in s else "Unavailable")
chart=window.rename("Observed").to_frame().reindex([*window.index,target])
chart.loc[[end,target],"Forecast"]=[window.iloc[-1],y]
st.line_chart(chart,color=["#147D73","#E17E32"])
st.caption("Uses the preceding 12 months. Earlier dates can overlap training data. The last month in the CSV may be historical.")

github_footer()
