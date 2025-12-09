import pandas as pd
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt
import numpy as np

# Load the CSV into a DataFrame
file_path = r"Risk Analyst Case study_092025.csv"
df = pd.read_csv(file_path)


# 1. Portfolio Snapshot At Start And End
percent_cols = [
    "Weight (%)",
    "Active Weight (%)",
    "%Contribution to Active Total Risk",
    "%Contribution to Total Risk",
]

for col in percent_cols:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace('%', '', regex=False)
            .str.replace(',', '', regex=False)
        )
        df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0 


df["refdate"] = pd.to_datetime(df["refdate"], format="%d/%m/%Y")


df = df.sort_values("refdate").reset_index(drop=True)
start_date = df["refdate"].iloc[0] 
end_date   = df["refdate"].iloc[-1]


delta = relativedelta(end_date, start_date)
totalMonths = delta.years * 12 + delta.months
analysisPeriodYears = totalMonths / 12

print("analysisPeriodYears (rounded to 2 dp):", round(analysisPeriodYears, 2))

numeric_cols = [
    "Total Risk",
    "Marginal Contribution to Total Risk",
    "Marginal Contribution to Active Total Risk",
    "Beta (Bmk)",
    "Contribution to Beta (Bmk)",
    "Market Capitalization",
    "Overall ESG Score",
    "Overall ESG Environmental Score",
    "Overall ESG Social Score",
    "Overall ESG Governance Score",
]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

for label, current_date in [("Start", start_date), ("End", end_date)]:
    df_date = df[df["refdate"] == current_date].copy()

    if df_date.empty:
        print(f"\nNo data found for {label.lower()} date {current_date.date()}")
        continue

    w = df_date["Weight (%)"] 
    a = df_date["Active Weight (%)"]
    n_holdings = df_date["Asset Name"].nunique()
    total_mv = df_date["Mkt Value"].sum()
    active_share = 0.5 * a.abs().sum()
    sum_active   = a.sum()
    sigma_i_dec = df_date["Total Risk"]
    port_total_risk = (w * sigma_i_dec).sum()
    port_tracking_error = (a * df_date["Marginal Contribution to Active Total Risk"]).sum()


    port_beta = df_date["Contribution to Beta (Bmk)"].sum()


    wa_mktcap = (w * df_date["Market Capitalization"]).sum()

    esg_overall_trend = (w * df_date["Overall ESG Rating Trend"]).sum()
    esg_overall = (w * df_date["Overall ESG Score"]).sum()
    esg_E       = (w * df_date["Overall ESG Environmental Score"]).sum()
    esg_S       = (w * df_date["Overall ESG Social Score"]).sum()
    esg_G       = (w * df_date["Overall ESG Governance Score"]).sum()

    print(f"\n----- {label} snapshot ({current_date.date()}) -----")
    print(f"Number Of  Holdings               : {n_holdings}")
    print(f"Total Portfolio MV                : {total_mv:,.0f}")
    print(f"Active Share                      : {active_share * 100:.2f}%")
    print(f"Portfolio Total Risk              : {port_total_risk:.2f}%")
    print(f"Portfolio Tracking Error          : {port_tracking_error * 100:.2f}%")
    print(f"Portfolio Beta (To Benchmark)     : {port_beta:.3f}")
    print(f"Weighted Avg Market Cap           : {wa_mktcap:,.0f}")
    print(f"Weighted ESG Rating Trend         : {esg_overall_trend:.2f}")
    print(f"Weighted ESG score (Overall)      : {esg_overall:.2f}")
    print(f"Weighted ESG Environmental Score  : {esg_E:.2f}")
    print(f"Weighted ESG Social Score         : {esg_S:.2f}")
    print(f"Weighted ESG Governance Score     : {esg_G:.2f}")
   
start_names = set(df[df["refdate"] == start_date]["Asset Name"])
end_names   = set(df[df["refdate"] == end_date]["Asset Name"])

overlap_names = start_names & end_names

holdings_retention_pct = len(overlap_names) / len(start_names) * 100.0
print("\n")
print(f"Holdings retention (start -> end): {holdings_retention_pct:.2f}%")
print(f"Names at start       : {len(start_names)}")
print(f"Names still at end   : {len(overlap_names)}")
print(f"New names at end only: {len(end_names - start_names)}")

def compute_snapshot_for_table(current_date):
    df_date = df[df["refdate"] == current_date].copy()

    w = df_date["Weight (%)"]
    a = df_date["Active Weight (%)"]

    n_holdings = df_date["Asset Name"].nunique()
    total_mv   = df_date["Mkt Value"].sum()

    active_share_pct = 0.5 * a.abs().sum() * 100.0

    sigma_i = df_date["Total Risk"]
    port_total_risk = (w * sigma_i).sum()

    port_tracking_error_pct = (
        a * df_date["Marginal Contribution to Active Total Risk"]
    ).sum() * 100.0

    port_beta = df_date["Contribution to Beta (Bmk)"].sum()
    wa_mktcap = (w * df_date["Market Capitalization"]).sum()

    esg_overall_trend = (w * df_date["Overall ESG Rating Trend"]).sum()
    esg_overall       = (w * df_date["Overall ESG Score"]).sum()
    esg_E             = (w * df_date["Overall ESG Environmental Score"]).sum()
    esg_S             = (w * df_date["Overall ESG Social Score"]).sum()
    esg_G             = (w * df_date["Overall ESG Governance Score"]).sum()

    return {
        "Number of holdings"               : n_holdings,
        "Total portfolio MV"               : total_mv,
        "Active share (%)"                 : active_share_pct,
        "Portfolio total risk (%)"         : port_total_risk,
        "Portfolio tracking error (%)"     : port_tracking_error_pct,
        "Portfolio beta"                   : port_beta,
        "Weighted avg market cap"          : wa_mktcap,
        "Weighted ESG rating trend"        : esg_overall_trend,
        "Weighted ESG score (overall)"     : esg_overall,
        "Weighted ESG Environmental score" : esg_E,
        "Weighted ESG Social score"        : esg_S,
        "Weighted ESG Governance score"    : esg_G,
    }

start_metrics = compute_snapshot_for_table(start_date)
end_metrics   = compute_snapshot_for_table(end_date)

metrics_order = list(start_metrics.keys())

def fmt_value(metric, v):
    if pd.isna(v):
        return "n/a"

    if "MV" in metric or "market cap" in metric:
        return f"{v:,.0f}"

    if "Number of holdings" in metric:
        return f"{int(v)}"

    if "beta" in metric.lower():
        return f"{v:.3f}"

    if "(%)" in metric or "share" in metric.lower() or "risk" in metric.lower() or "error" in metric.lower():
        return f"{v:.2f}%"

    return f"{v:.2f}"

cell_text = []
pct_colors = []

for metric in metrics_order:
    s = start_metrics[metric]
    e = end_metrics[metric]


    if pd.isna(s) or s == 0:
        pct_change = np.nan
    else:
        pct_change = (e - s) / abs(s) * 100.0

    if np.isnan(pct_change):
        pct_str = "n/a"
        color = "black"
    else:
        if pct_change > 0:
            pct_str = f"▲ {pct_change:.2f}%"
            color = "green"
        elif pct_change < 0:
            pct_str = f"▼ {pct_change:.2f}%"
            color = "red"
        else:
            pct_str = f"{pct_change:.2f}%"
            color = "black"

    row = [
        metric,
        fmt_value(metric, s),
        fmt_value(metric, e),
        pct_str,
    ]
    cell_text.append(row)
    pct_colors.append(color)


fig_height = 0.25 *len(metrics_order) + 0.5
fig, ax = plt.subplots(figsize=(10, fig_height))
ax.axis("off")

table = ax.table(
    cellText=cell_text,
    colLabels=["Metric", "Start", "End", "% Change"],
    loc="center",
    cellLoc="right",
    colLoc="right",
)


for j in range(4):
    header_cell = table[0, j]
    header_cell.get_text().set_fontweight("bold")


for i in range(1, len(metrics_order) + 1):
    table[i, 0].get_text().set_ha("left")


for i, color in enumerate(pct_colors, start=1): 
    cell = table[i, 3]
    cell.get_text().set_color(color)

ax.set_title(
    f"Portfolio Snapshot – Start ({start_date.date()}) vs End ({end_date.date()})",
    fontsize=20,
    pad=10,
)

plt.tight_layout()
plt.show()

# 2. Top 10 Holdings, Start And End
for label, current_date in [("Start", start_date), ("End", end_date)]:
    df_date = df[df["refdate"] == current_date].copy()

    if df_date.empty:
        print(f"\nNo data found for {label.lower()} date {current_date.date()}")
        continue

    holdings = (
        df_date.groupby("Asset Name", as_index=False)
        .agg({
            #"Mkt Value": "sum",
            "Weight (%)": "sum",
        })
    )

    top10 = (
        holdings
        .sort_values("Weight (%)", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    top10.insert(0, "Rank", range(1, len(top10) + 1))

    print(f"\nTop 10 holdings by weight on {label.lower()} date ({current_date.date()}):")
    print(
        top10.to_string(
            index=False,
            formatters={
                "Mkt Value":   lambda x: f"{x:,.0f}",
                "Weight (%)":  lambda x: f"{x * 100:.2f}%",
            },
        )
    )

for label, current_date in [("Start", start_date), ("End", end_date)]:
    df_date = df[df["refdate"] == current_date].copy()

    if df_date.empty:
        continue

    holdings = (
        df_date.groupby("Asset Name", as_index=False)
        .agg({
            "Mkt Value": "sum", 
            "Weight (%)": "sum",
        })
    )

    top10 = (
        holdings
        .sort_values("Weight (%)", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    top10.insert(0, "Rank", range(1, len(top10) + 1))

    cell_text = []
    for _, row in top10.iterrows():
        cell_text.append([
            int(row["Rank"]),
            row["Asset Name"],
            f"{row['Weight (%)'] * 100:.2f}%",
        ])

    col_labels = ["Rank", "Asset Name", "Weight (%)"]

    fig_height = 0.25 * len(top10) + 0.5 
    fig, ax = plt.subplots(figsize=(10, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="right",
        colLoc="right",
    )

    for j in range(len(col_labels)):
        header_cell = table[0, j]
        header_cell.get_text().set_fontweight("bold")


    for i in range(1, len(top10) + 1):
        table[i, 1].get_text().set_ha("left")

    ax.set_title(
        f"Top 10 holdings by weight – {label} date ({current_date.date()})",
        fontsize=20,
        pad=10,
    )

    plt.tight_layout()
    plt.show()


# 3. GICS Classification
def clean_sector(series):
    return (
        series.astype(str)
        .str.strip()
        .replace(
            {
                "": np.nan,
                "NULL": np.nan,
                "Null": np.nan,
                "null": np.nan,
                "NaN": np.nan,
                "nan": np.nan,
            }
        )
        .fillna("Cash / FX / Other")
    )

all_sectors = set()

for current_date in [start_date, end_date]:
    df_date = df[df["refdate"] == current_date].copy()
    if df_date.empty or "GICS_sector" not in df_date.columns:
        continue

    sectors_clean = clean_sector(df_date["GICS_sector"])
    all_sectors.update(sectors_clean.unique())

all_sectors = sorted(all_sectors)
if hasattr(plt, "colormaps"):
    cmap = plt.colormaps["tab20"]
else:
    cmap = plt.get_cmap("tab20")

sector_color_map = {
    sector: cmap(i / max(1, len(all_sectors) - 1))
    for i, sector in enumerate(all_sectors)
}

for label, current_date in [("Start", start_date), ("End", end_date)]:
    df_date = df[df["refdate"] == current_date].copy()

    if df_date.empty:
        print(f"\nNo data found for {label.lower()} date {current_date.date()}")
        continue

    if "GICS_sector" not in df_date.columns:
        print("\nColumn 'GICS_sector' not found in DataFrame.")
        break

    df_date["GICS_sector"] = clean_sector(df_date["GICS_sector"])

    sector_weights = (
        df_date
        .groupby("GICS_sector", as_index=False)["Weight (%)"]
        .sum()
        .sort_values("Weight (%)", ascending=False)
    )

    print(f"\nGICS sector weights on {label.lower()} date ({current_date.date()}):")
    print(
        sector_weights.to_string(
            index=False,
            formatters={"Weight (%)": lambda x: f"{x * 100:.2f}%"},
        )
    )

    sizes  = sector_weights["Weight (%)"].values
    labels = sector_weights["GICS_sector"].values

    colors = [sector_color_map[s] for s in labels]

    plt.figure()
    wedges, texts, autotexts = plt.pie(
        sizes,
        labels=None,
        autopct="%1.1f%%",
        pctdistance=0.8,
        colors=colors,
    )

    plt.legend(
        wedges,
        labels,
        title="GICS Sector",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )

    plt.title(f"GICS sector weights - {label} ({current_date.date()})")
    plt.tight_layout()
    plt.show()

# 4. Country Of Exposure
def clean_country(series):
    return (
        series.astype(str)
        .str.strip()
        .replace(
            {
                "": np.nan,
                "NULL": np.nan,
                "Null": np.nan,
                "null": np.nan,
                "NaN": np.nan,
                "nan": np.nan,
            }
        )
        .fillna("Other / Unclassified")
    )

all_countries = set()

for current_date in [start_date, end_date]:
    df_date = df[df["refdate"] == current_date].copy()
    if df_date.empty or "Country Of Exposure" not in df_date.columns:
        continue

    df_date["Country Of Exposure"] = clean_country(df_date["Country Of Exposure"])

    country_weights_tmp = (
        df_date
        .groupby("Country Of Exposure", as_index=False)["Weight (%)"]
        .sum()
    )

    country_weights_tmp = country_weights_tmp[country_weights_tmp["Weight (%)"] > 0.0]

    all_countries.update(country_weights_tmp["Country Of Exposure"].unique())


all_countries = sorted(all_countries)
if hasattr(plt, "colormaps"):
    cmap = plt.colormaps["tab20"]
else:
    cmap = plt.get_cmap("tab20")

country_color_map = {
    country: cmap(i / max(1, len(all_countries) - 1))
    for i, country in enumerate(all_countries)
}

for label, current_date in [("Start", start_date), ("End", end_date)]:
    df_date = df[df["refdate"] == current_date].copy()

    if df_date.empty:
        print(f"\nNo data found for {label.lower()} date {current_date.date()}")
        continue

    if "Country Of Exposure" not in df_date.columns:
        print("\nColumn 'Country Of Exposure' not found in DataFrame.")
        break

    df_date["Country Of Exposure"] = clean_country(df_date["Country Of Exposure"])

    country_weights = (
        df_date
        .groupby("Country Of Exposure", as_index=False)["Weight (%)"]
        .sum()
    )

    country_weights = country_weights[country_weights["Weight (%)"] > 0.0]

    country_weights = country_weights.sort_values("Weight (%)", ascending=False)

    print(f"\nCountry exposures on {label.lower()} date ({current_date.date()}):")
    print(
        country_weights.to_string(
            index=False,
            formatters={
                "Weight (%)": lambda x: f"{x * 100:.2f}%"
            },
        )
    )

    sizes  = country_weights["Weight (%)"].values  
    labels = country_weights["Country Of Exposure"].values

    colors = [country_color_map.get(c, "#cccccc") for c in labels]

    plt.figure()
    wedges, texts, autotexts = plt.pie(
        sizes,
        labels=None,             
        autopct="%1.1f%%",      
        pctdistance=0.8,
        colors=colors,
    )

    plt.legend(
        wedges,
        labels,
        title="Country Of Exposure",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )

    plt.title(f"Country exposure - {label} ({current_date.date()})")
    plt.tight_layout()
    plt.show()
    
    
# 5. Cummulative Return
df["Market Capitalization"] = pd.to_numeric(df["Market Capitalization"], errors="coerce")

mkt_value_by_date = (
    df.groupby("refdate")["Mkt Value"]
      .sum()
      .sort_index()
)
tmp = df.copy()
tmp["w_x_mcap"] = tmp["Weight (%)"] * tmp["Market Capitalization"]

agg = (
    tmp.groupby("refdate")
       .agg(
           w_mcap=("w_x_mcap", "sum"),
           w_sum=("Weight (%)", "sum"),
       )
       .sort_index()
)

avg_mcap_by_date = agg["w_mcap"] / agg["w_sum"].replace(0, np.nan)

common_idx = mkt_value_by_date.index.intersection(avg_mcap_by_date.index)

mv_index   = (mkt_value_by_date.loc[common_idx] /
              mkt_value_by_date.loc[common_idx].iloc[0]) * 100.0

mcap_index = (avg_mcap_by_date.loc[common_idx] /
              avg_mcap_by_date.loc[common_idx].iloc[0]) * 100.0

plt.figure(figsize=(10, 5))
plt.plot(common_idx, mv_index.values, label="Portfolio MV")
plt.plot(common_idx, mcap_index.values, label="Weighted Avg Market Cap")

plt.title("Cumulative Returns: Portfolio vs Weighted Market Cap")
plt.xlabel("Date")
#plt.ylabel("Index Level (Base = 100)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# 6. Performance Analysis
def clean_sector(series):
    return (
        series.astype(str)
        .str.strip()
        .replace(
            {
                "": np.nan,
                "NULL": np.nan,
                "Null": np.nan,
                "null": np.nan,
                "NaN": np.nan,
                "nan": np.nan,
            }
        )
        .fillna("Cash / FX / Other")
    )

df["GICS_sector"] = clean_sector(df["GICS_sector"])

sector_mv_by_date = (
    df.groupby(["refdate", "GICS_sector"])["Mkt Value"]
      .sum()
      .unstack(fill_value=0)
      .sort_index()
)


sector_mv_by_date = sector_mv_by_date.loc[:, sector_mv_by_date.loc[start_date] != 0]

sector_mv_start = sector_mv_by_date.iloc[0]
sector_mv_end   = sector_mv_by_date.iloc[-1]


port_mv_start = sector_mv_start.sum()
port_mv_end   = sector_mv_end.sum()
port_return   = port_mv_end / port_mv_start - 1

print(f"Portfolio return over period (MV-based): {port_return * 100:.2f}%")

sector_contrib = (sector_mv_end - sector_mv_start) / port_mv_start 
sector_contrib_pct = sector_contrib * 100.0

sector_w_start = sector_mv_start / port_mv_start * 100.0
sector_w_end   = sector_mv_end / port_mv_end * 100.0

sector_attr = (
    pd.DataFrame({
        "Start Weight (%)": sector_w_start,
        "End Weight (%)":   sector_w_end,
        "Return Contribution (pp)": sector_contrib_pct,
    })
    .sort_values("Return Contribution (pp)", ascending=False)
)

sector_attr = sector_attr[sector_attr["Return Contribution (pp)"].abs() > 1e-6]


print("\nSector contribution to portfolio return (percentage points):")
print(
    sector_attr.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)

plt.figure(figsize=(8, 5))

values = sector_attr["Return Contribution (pp)"]
bars = plt.barh(
    sector_attr.index,
    values,
)

plt.axvline(0, color="black", linewidth=0.8)
plt.title("Sector Contribution to Portfolio Return (percentage points)")
plt.xlabel("Contribution (pp)")
plt.gca().invert_yaxis() 


max_abs = np.max(np.abs(values))
padding = 0.02 * max_abs 

for bar, val in zip(bars, values):
    x = bar.get_width()
    y = bar.get_y() + bar.get_height() / 2

    if val >= 0:
        x_text = x - padding
        ha = "right"
    else:
        x_text = x + padding
        ha = "left"

    plt.text(
        x_text,
        y,
        f"{val:.2f}%",
        va="center",
        ha=ha,
        color="black",
    )

plt.tight_layout()
plt.show()


sector_attr_share = sector_attr[sector_attr["Return Contribution (pp)"].abs() > 1e-6].copy()

total_contrib_pp = sector_attr_share["Return Contribution (pp)"].sum()

if np.isclose(total_contrib_pp, 0):
    raise ValueError("Total contribution is ~0; cannot compute shares of return.")

sector_attr_share["Share of Total Return (%)"] = (
    sector_attr_share["Return Contribution (pp)"] / total_contrib_pp * 100.0
)

sector_attr_share = sector_attr_share.sort_values(
    "Share of Total Return (%)", ascending=False
)

print("\nSector share of total portfolio return (sums to 100%):")
print(
    sector_attr_share[["Share of Total Return (%)"]].to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)

plt.figure(figsize=(8, 5))

shares = sector_attr_share["Share of Total Return (%)"]
bars = plt.barh(
    sector_attr_share.index,
    shares,
    color="green",  
)

plt.axvline(0, color="black", linewidth=0.8)
plt.title("Sector Share of Total Portfolio Return (sums to 100%)")
plt.xlabel("Share of Total Return (%)")
plt.gca().invert_yaxis()  

max_abs = np.max(np.abs(shares))
padding = 0.02 * max_abs

for bar, val in zip(bars, shares):
    x = bar.get_width()
    y = bar.get_y() + bar.get_height() / 2

    if val >= 0:
        x_text = x - padding
        ha = "right"
    else:
        x_text = x + padding
        ha = "left"

    plt.text(
        x_text,
        y,
        f"{val:.1f}%",
        va="center",
        ha=ha,
        color="black",
    )

plt.tight_layout()
plt.show()


total_contrib_pp = sector_attr["Return Contribution (pp)"].sum()

if np.isclose(total_contrib_pp, 0):
    raise ValueError("Total contribution is ~0; cannot compute shares of return.")

sector_punch = sector_attr.copy()
sector_punch["Share of Total Return (%)"] = (
    sector_punch["Return Contribution (pp)"] / total_contrib_pp * 100.0
)

sector_punch["Avg Weight (%)"] = (
    sector_punch["Start Weight (%)"] + sector_punch["End Weight (%)"]
) / 2.0


sector_punch["Punch Ratio"] = (
    sector_punch["Share of Total Return (%)"] /
    sector_punch["Avg Weight (%)"]
)

sector_punch = sector_punch[
    (sector_punch["Avg Weight (%)"].abs() > 1e-3)
]

sector_punch = sector_punch.sort_values("Punch Ratio", ascending=False)

print("\nSector 'Punch Ratio' (share of return vs share of capital):")
print(
    sector_punch[["Avg Weight (%)",
                  "Share of Total Return (%)",
                  "Punch Ratio"]].to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)

plt.figure(figsize=(8, 5))

ratios = sector_punch["Punch Ratio"]
bars = plt.barh(
    sector_punch.index,
    ratios,
)

plt.axvline(1.0, color="black", linewidth=0.8) 
plt.title("Sector 'Punch Ratio' – Share of Return vs Share of Capital")
plt.xlabel("Punch Ratio (1.0 = in line with weight)")
plt.gca().invert_yaxis() 

max_abs = np.max(np.abs(ratios))
padding = 0.02 * max_abs

for bar, val in zip(bars, ratios):
    x = bar.get_width()
    y = bar.get_y() + bar.get_height() / 2

    if val >= 1:
        x_text = x - padding
        ha = "right"
    else:
        x_text = x + padding
        ha = "left"

    plt.text(
        x_text,
        y,
        f"{val:.2f}x",
        va="center",
        ha=ha,
        color="black",
    )

plt.tight_layout()
plt.show()

df["GICS_sector"] = clean_sector(df["GICS_sector"])
#print(df["GICS_sector"].unique()) 
df["Total Risk"] = pd.to_numeric(df["Total Risk"], errors="coerce")

sector_mv_by_date = (
    df.groupby(["refdate", "GICS_sector"])["Mkt Value"]
      .sum()
      .unstack(fill_value=0)
      .sort_index()
)

sector_mv_start = sector_mv_by_date.iloc[0]
sector_mv_end   = sector_mv_by_date.iloc[-1]

sector_ret_dec = (sector_mv_end / sector_mv_start.replace(0, np.nan)) - 1.0
print(sector_ret_dec)

df_start = df[df["refdate"] == start_date].copy()
df_end   = df[df["refdate"] == end_date].copy()

risk_start_pct = (
    df_start.groupby("GICS_sector")["Total Risk"]
            .mean()
)

risk_end_pct = (
    df_end.groupby("GICS_sector")["Total Risk"]
          .mean()
)

risk_start_pct = risk_start_pct.reindex(sector_ret_dec.index)
risk_end_pct   = risk_end_pct.reindex(sector_ret_dec.index)

avg_risk_pct = (risk_start_pct + risk_end_pct) / 2.0 


valid = (
    sector_ret_dec.notna()
    & avg_risk_pct.notna()
    & (avg_risk_pct != 0)
)



sector_sharpe = sector_ret_dec[valid] / (avg_risk_pct[valid] / 100.0)

sector_sharpe_df = pd.DataFrame({
    "Sector Return (%)":      sector_ret_dec[valid] * 100.0,
    "Avg Total Risk (%)":     avg_risk_pct[valid],
    "Approx Sharpe (R/Risk)": sector_sharpe,
}).sort_values("Approx Sharpe (R/Risk)", ascending=False)

print("\nApprox sector-level Sharpe ratio (Return / Avg Total Risk):")
print(
    sector_sharpe_df.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)

plt.figure(figsize=(8, 5))
ratios = sector_sharpe_df["Approx Sharpe (R/Risk)"]
bars = plt.barh(
    sector_sharpe_df.index,
    ratios,
)

plt.axvline(1.0, color="black", linewidth=0.8)  # optional reference line
plt.title("Approx Sector Sharpe Ratio\n(Return / Avg Total Risk)")
plt.xlabel("Approx Sharpe (R / Risk)")
plt.gca().invert_yaxis()

max_abs = np.max(np.abs(ratios))
padding = 0.02 * max_abs if max_abs > 0 else 0.1

for bar, val in zip(bars, ratios):
    x = bar.get_width()
    y = bar.get_y() + bar.get_height() / 2

    if val >= 1:
        x_text = x - padding
        ha = "right"
    else:
        x_text = x + padding
        ha = "left"

    plt.text(
        x_text,
        y,
        f"{val:.2f}x",
        va="center",
        ha=ha,
        color="black",
    )

plt.tight_layout()
plt.show()

# 7. ESG Analysis
esg_cols = [
    "Overall ESG Rating Trend",
    "Overall ESG Score",
    "Overall ESG Environmental Score",
    "Overall ESG Social Score",
    "Overall ESG Governance Score",
]

for col in esg_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

g = df.groupby("refdate")

w_col = "Weight (%)"

def weighted_esg(col_name):
    return g.apply(lambda x: (x[w_col] * x[col_name]).sum())

esg_ts = pd.DataFrame({
    "ESG_Score":          weighted_esg("Overall ESG Score"),
    "ESG_Env":            weighted_esg("Overall ESG Environmental Score"),
    "ESG_Soc":            weighted_esg("Overall ESG Social Score"),
    "ESG_Gov":            weighted_esg("Overall ESG Governance Score"),
    "ESG_Rating_Trend":   weighted_esg("Overall ESG Rating Trend"),
}).sort_index()


esg_ts["Weighted_ESG_Avg"] = (
    esg_ts[["ESG_Env", "ESG_Soc", "ESG_Gov"]].mean(axis=1)
)



plt.figure(figsize=(9, 5))
plt.plot(esg_ts.index, esg_ts["ESG_Score"],        label="Overall ESG Score")
plt.plot(esg_ts.index, esg_ts["ESG_Env"],          label="Environmental")
plt.plot(esg_ts.index, esg_ts["ESG_Soc"],          label="Social")
plt.plot(esg_ts.index, esg_ts["ESG_Gov"],          label="Governance")


plt.title("Portfolio ESG Scores Over Time")
plt.xlabel("Date")
plt.ylabel("Score")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


df["GICS_sector"] = clean_sector(df["GICS_sector"])
df["Overall ESG Score"] = pd.to_numeric(df["Overall ESG Score"], errors="coerce")

def sector_avg_esg(group):
    esg = group["Overall ESG Score"]
    w   = group["Weight (%)"]          

    mask = esg.notna() & w.notna()
    if mask.sum() == 0:
        return np.nan

    esg = esg[mask]
    w   = w[mask]

    w_sum = w.sum()
    if np.isclose(w_sum, 0.0):
        return esg.mean()

    return np.average(esg, weights=w)

sector_esg_avg = (
    df.groupby("GICS_sector")
      .apply(sector_avg_esg)
      .dropna()
      .sort_values(ascending=False)
)

sector_esg_table = sector_esg_avg.to_frame(name="Avg Overall ESG Score")

cell_text = []
for rank, (sector, row) in enumerate(sector_esg_table.iterrows(), start=1):
    score = row["Avg Overall ESG Score"]
    cell_text.append([
        rank,
        sector,
        f"{score:.2f}",
    ])

col_labels = ["Rank", "Sector", "Avg Overall ESG Score"]

fig_height = 0.25 * len(cell_text) + 0.25
fig, ax = plt.subplots(figsize=(8, fig_height))
ax.axis("off")

table = ax.table(
    cellText=cell_text,
    colLabels=col_labels,
    loc="center",
    cellLoc="right",
    colLoc="right",
)

for j in range(len(col_labels)):
    header_cell = table[0, j]
    header_cell.get_text().set_fontweight("bold")


for i in range(1, len(cell_text) + 1):
    table[i, 1].get_text().set_ha("left")

ax.set_title(
    "Average Overall ESG Score by Sector",
    fontsize=12,
    pad=10,
)

plt.tight_layout()
plt.show()

















