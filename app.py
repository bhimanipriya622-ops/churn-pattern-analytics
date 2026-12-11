import pandas as pd, numpy as np, streamlit as st, plotly.express as px
st.set_page_config(page_title="European Bank Churn Analytics", layout="wide")
@st.cache_data
def load():
    d = pd.read_csv("bank_segmented.csv")
    d["AgeGroup"] = pd.Categorical(d.AgeGroup, ["<30", "30-45", "46-60", "60+"], ordered=True)
    d["TenureGroup"] = pd.Categorical(d.TenureGroup, ["New (0-2 yrs)", "Mid-term (3-6 yrs)", "Long-term (7-10 yrs)"], ordered=True)
    d["CreditBand"] = pd.Categorical(d.CreditBand, ["Low (<600)", "Medium (600-699)", "High (700+)"], ordered=True)
    d["BalanceSegment"] = pd.Categorical(d.BalanceSegment, ["Zero balance", "Low balance", "High balance"], ordered=True)
    return d
df = load()
HV = df.Balance.quantile(.75)  # fixed definition from the full portfolio
st.title("Customer Segmentation & Churn Pattern Analytics - European Banking")
st.caption(f"High-value customer = balance in the top 25% of the whole portfolio (>= {HV:,.0f}). Filters in the sidebar update every KPI and chart.")
with st.sidebar:
    st.header("Segment filters")
    geo = st.multiselect("Country", sorted(df.Geography.unique()), sorted(df.Geography.unique()))
    gen = st.multiselect("Gender", sorted(df.Gender.unique()), sorted(df.Gender.unique()))
    age = st.multiselect("Age group", list(df.AgeGroup.cat.categories), list(df.AgeGroup.cat.categories))
    cre = st.multiselect("Credit band", list(df.CreditBand.cat.categories), list(df.CreditBand.cat.categories))
    ten = st.multiselect("Tenure group", list(df.TenureGroup.cat.categories), list(df.TenureGroup.cat.categories))
    bal = st.multiselect("Balance segment", list(df.BalanceSegment.cat.categories), list(df.BalanceSegment.cat.categories))
    act = st.multiselect("Activity", ["Active", "Inactive"], ["Active", "Inactive"])
f = df[df.Geography.isin(geo) & df.Gender.isin(gen) & df.AgeGroup.isin(age) & df.CreditBand.isin(cre) & df.TenureGroup.isin(ten) & df.BalanceSegment.isin(bal) & df.Active.isin(act)]
if f.empty:
    st.warning("No customers match these filters."); st.stop()
overall = f.Exited.mean()
hv = f[f.HighValue == 1]
hvr = hv.Exited.mean() if len(hv) else np.nan
ia, ac = f[f.Active == "Inactive"], f[f.Active == "Active"]
gap = (ia.Exited.mean() - ac.Exited.mean()) * 100 if len(ia) and len(ac) else np.nan
geo_rate = f.groupby("Geography").Exited.mean()
worst = geo_rate.idxmax()
c = st.columns(5)
c[0].metric("Overall churn rate", f"{overall:.1%}", f"{len(f):,} customers")
c[1].metric("High-value churn ratio", "n/a" if np.isnan(hvr) else f"{hvr:.1%}", None if np.isnan(hvr) else f"{len(hv):,} high-value customers", delta_color="off")
c[2].metric("Highest-risk country", worst, f"index {geo_rate.max()/overall:.2f}", delta_color="off")
c[3].metric("Engagement drop gap", "n/a" if np.isnan(gap) else f"{gap:.1f} pp", "inactive minus active churn", delta_color="off")
c[4].metric("Balance of churned customers", f"{f.loc[f.Exited==1,'Balance'].sum()/1e6:,.1f}M", f"{f.loc[f.Exited==1,'Balance'].sum()/max(f.Balance.sum(),1):.1%} of balances", delta_color="off")
t1, t2, t3, t4, t5 = st.tabs(["Overall Churn Summary", "Geography", "Age & Tenure", "High-Value Explorer", "Drill-down"])
def rate(col):
    g = f.groupby(col, observed=True).Exited.agg(customers="size", churned="sum", churn_rate="mean").reset_index()
    g["share_of_churn"] = g.churned / max(f.Exited.sum(), 1); g["risk_index"] = g.churn_rate / overall if overall else np.nan
    return g
def bar(g, x, title):
    fig = px.bar(g, x=x, y="churn_rate", text=g.churn_rate.map("{:.1%}".format), title=title, color_discrete_sequence=["#14213d"])
    fig.add_hline(y=overall, line_dash="dash", line_color="#e76f51"); fig.update_yaxes(tickformat=".0%"); fig.update_traces(textposition="outside"); return fig
with t1:
    a, b = st.columns(2)
    p = f.Status.value_counts().reset_index()
    a.plotly_chart(px.pie(p, names="Status", values="count", hole=.5, color="Status", color_discrete_map={"Retained": "#2a9d8f", "Churned": "#e76f51"}, title="Churned vs retained"), width="stretch")
    g = rate("NumOfProducts"); g["NumOfProducts"] = g.NumOfProducts.astype(str)
    b.plotly_chart(bar(g, "NumOfProducts", "Churn rate by number of products"), width="stretch")
    s = st.selectbox("Segment view", ["Gender", "CreditBand", "BalanceSegment", "Active", "HasCrCard"])
    g = rate(s); g[s] = g[s].astype(str)
    st.plotly_chart(bar(g, s, f"Churn rate by {s}"), width="stretch")
    st.dataframe(g.style.format({"churn_rate": "{:.1%}", "share_of_churn": "{:.1%}", "risk_index": "{:.2f}"}), width="stretch", hide_index=True)
with t2:
    g = rate("Geography"); a, b = st.columns(2)
    a.plotly_chart(bar(g, "Geography", "Churn rate by country"), width="stretch")
    b.plotly_chart(px.bar(g, x="Geography", y="risk_index", title="Geographic Risk Index (1.0 = portfolio average)", color_discrete_sequence=["#e76f51"]), width="stretch")
    st.dataframe(g.style.format({"churn_rate": "{:.1%}", "share_of_churn": "{:.1%}", "risk_index": "{:.2f}"}), width="stretch", hide_index=True)
    h = f.pivot_table(index="Geography", columns="AgeGroup", values="Exited", aggfunc="mean", observed=True)
    st.plotly_chart(px.imshow(h * 100, text_auto=".1f", color_continuous_scale="OrRd", title="Churn % by country and age group"), width="stretch")
with t3:
    a, b = st.columns(2)
    a.plotly_chart(bar(rate("AgeGroup"), "AgeGroup", "Churn rate by age group"), width="stretch")
    g = rate("TenureGroup"); g["TenureGroup"] = g.TenureGroup.astype(str)
    b.plotly_chart(bar(g, "TenureGroup", "Churn rate by tenure group"), width="stretch")
    x = f.groupby(["Tenure", "AgeGroup"], observed=True).Exited.mean().reset_index()
    st.plotly_chart(px.line(x, x="Tenure", y="Exited", color="AgeGroup", markers=True, title="Churn rate by tenure year and age group").update_yaxes(tickformat=".0%"), width="stretch")
with t4:
    if hv.empty:
        st.info("No high-value customers in the current filter.")
    else:
        a, b = st.columns(2)
        cmp = pd.DataFrame({"Group": ["High-value", "Other"], "Churn rate": [hvr, f[f.HighValue == 0].Exited.mean()]})
        a.plotly_chart(px.bar(cmp, x="Group", y="Churn rate", text=cmp["Churn rate"].map("{:.1%}".format), title="High-value vs other customers").update_yaxes(tickformat=".0%"), width="stretch")
        hv2 = hv.assign(Outcome=hv.Status)
        b.plotly_chart(px.scatter(hv2, x="EstimatedSalary", y="Balance", color="Outcome", opacity=.6, color_discrete_map={"Retained": "#2a9d8f", "Churned": "#e76f51"}, title="Salary vs balance (high-value customers)"), width="stretch")
        r = hv.loc[hv.Exited == 1, "Balance"].sum()
        st.metric("Balance held by churned high-value customers (revenue at risk proxy)", f"{r/1e6:,.1f}M", f"{hv.Exited.sum():,} customers")
        st.dataframe(hv[hv.Exited == 1].sort_values("Balance", ascending=False).head(50)[["CustomerId", "Geography", "Gender", "Age", "Tenure", "Balance", "EstimatedSalary", "NumOfProducts", "Active"]], width="stretch", hide_index=True)
with t5:
    dims = ["Geography", "Gender", "AgeGroup", "CreditBand", "TenureGroup", "BalanceSegment", "Active"]
    d1 = st.selectbox("First dimension", dims, 0); d2 = st.selectbox("Second dimension", [x for x in dims if x != d1], 1)
    m = st.slider("Minimum customers per cell", 1, 300, 50)
    g = f.groupby([d1, d2], observed=True).Exited.agg(customers="size", churned="sum", churn_rate="mean").reset_index()
    g = g[g.customers >= m].sort_values("churn_rate", ascending=False)
    st.dataframe(g.assign(**{d1: g[d1].astype(str), d2: g[d2].astype(str)}).style.format({"churn_rate": "{:.1%}"}), width="stretch", hide_index=True)
