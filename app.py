import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Load the CSV file properly
df = pd.read_csv("greenlens_esg_dataset.csv")


print(f"Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Companies: {df['company_name'].unique()}")
print(f"Time period: {df['year'].min()} to {df['year'].max()}")

class ESGDataProcessor:
    def __init__(self, df):
        self.df = df.copy()

    def preprocess_data(self):
        # Handle missing values
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        self.df[numeric_columns] = self.df[numeric_columns].fillna(self.df[numeric_columns].median())

        # Create composite metrics
        self.df['total_emissions'] = self.df['scope1_emissions_tco2e'] + self.df['scope2_emissions_tco2e'] + self.df['scope3_emissions_tco2e']
        self.df['waste_recycled_tonnes'] = self.df['waste_generated_tonnes'] * self.df['waste_recycled_pct']
        self.df['water_recycled_m3'] = self.df['water_withdrawal_m3'] * self.df['water_recycled_pct']

        return self.df

    def calculate_esg_scores(self):
        # Normalize metrics to 0-100 scale
        def normalize(series):
            return (series - series.min()) / (series.max() - series.min()) * 100

        # Environmental Score (40% weight)
        env_metrics = ['renewable_energy_share_pct', 'water_recycled_pct', 'waste_recycled_pct']
        env_scores = []
        for metric in env_metrics:
            if metric == 'emissions_intensity_tco2e_per_musd':
                # Lower is better for emissions intensity
                normalized = 100 - normalize(self.df[metric])
            else:
                normalized = normalize(self.df[metric])
            env_scores.append(normalized)

        env_score = pd.concat(env_scores, axis=1).mean(axis=1) * 0.4

        # Social Score (35% weight)
        social_metrics = ['female_pct', 'minority_pct', 'avg_training_hours_per_employee',
                         'employee_engagement_score', 'pay_equity_ratio_female_to_male']
        social_scores = [normalize(self.df[metric]) for metric in social_metrics]
        social_score = pd.concat(social_scores, axis=1).mean(axis=1) * 0.35

        # Governance Score (25% weight)
        gov_metrics = ['independent_directors_pct', 'board_gender_diversity_pct',
                      'anti_corruption_training_pct', 'esg_policy_coverage_pct']
        gov_scores = [normalize(self.df[metric]) for metric in gov_metrics]
        gov_score = pd.concat(gov_scores, axis=1).mean(axis=1) * 0.25

        self.df['calculated_esg_score'] = env_score + social_score + gov_score
        return self.df

# Process the data
processor = ESGDataProcessor(df)
df_processed = processor.preprocess_data()
df_processed = processor.calculate_esg_scores()

print("Data processing completed!")
print(f"Sample calculated ESG scores: {df_processed['calculated_esg_score'].head()}")

class ESGAnalytics:
    def __init__(self, df):
        self.df = df

    def get_company_performance(self):
        company_perf = self.df.groupby('company_name').agg({
            'calculated_esg_score': 'mean',
            'total_emissions': 'sum',
            'renewable_energy_share_pct': 'mean',
            'female_pct': 'mean',
            'employee_engagement_score': 'mean',
            'revenue_usd_m': 'sum'
        }).round(2)
        return company_perf

    def get_emissions_breakdown(self):
        emissions = self.df.groupby('company_name')[['scope1_emissions_tco2e', 'scope2_emissions_tco2e', 'scope3_emissions_tco2e']].sum()
        emissions['total_emissions'] = emissions.sum(axis=1)
        return emissions

    def get_trend_analysis(self):
        trend = self.df.groupby(['company_name', 'year', 'quarter']).agg({
            'calculated_esg_score': 'mean',
            'total_emissions': 'sum',
            'renewable_energy_share_pct': 'mean'
        }).reset_index()
        return trend

# Perform analytics
analytics = ESGAnalytics(df_processed)
company_performance = analytics.get_company_performance()
emissions_breakdown = analytics.get_emissions_breakdown()
trend_analysis = analytics.get_trend_analysis()

print("\nCompany Performance Summary:")
print(company_performance)

# Create Visualizations
def create_esg_dashboard(df):
    # ESG Scores by Company
    fig1 = px.bar(df.groupby('company_name')['calculated_esg_score'].mean().reset_index(),
                 x='company_name', y='calculated_esg_score',
                 title='Average ESG Score by Company',
                 color='calculated_esg_score',
                 color_continuous_scale='Plasma') # Changed color scale

    # Emissions Breakdown
    emissions_data = df.groupby('company_name')[['scope1_emissions_tco2e', 'scope2_emissions_tco2e', 'scope3_emissions_tco2e']].sum().reset_index()
    fig2 = px.bar(emissions_data, x='company_name',
                 y=['scope1_emissions_tco2e', 'scope2_emissions_tco2e', 'scope3_emissions_tco2e'],
                 title='Emissions Breakdown by Company',
                 labels={'value': 'Emissions (tCO2e)', 'variable': 'Scope'},
                 color_discrete_sequence=px.colors.qualitative.Set2) # Changed color scale

    # Renewable Energy Trend
    renewable_trend = df.groupby(['year', 'quarter', 'company_name'])['renewable_energy_share_pct'].mean().reset_index()
    fig3 = px.line(renewable_trend, x='quarter', y='renewable_energy_share_pct', color='company_name',
                  title='Renewable Energy Share Trend',
                  labels={'renewable_energy_share_pct': 'Renewable Energy %'},
                  color_discrete_sequence=px.colors.sequential.Viridis) # Changed color scale here

    # Diversity Metrics
    diversity_data = df.groupby('company_name')[['female_pct', 'minority_pct']].mean().reset_index()
    fig4 = px.bar(diversity_data, x='company_name', y=['female_pct', 'minority_pct'],
                 title='Diversity Metrics by Company',
                 barmode='group',
                 labels={'value': 'Percentage (%)', 'variable': 'Metric'},
                 color_discrete_sequence=px.colors.qualitative.Pastel) # Changed color scale

    return fig1, fig2, fig3, fig4

# Generate visualizations
fig1, fig2, fig3, fig4 = create_esg_dashboard(df_processed)

# Save visualizations
fig1.write_html("esg_scores_by_company.html")
fig2.write_html("emissions_breakdown.html")
fig3.write_html("renewable_energy_trend.html")
fig4.write_html("diversity_metrics.html")

print("\nVisualizations created and saved!")

# Streamlit App
def create_streamlit_app(df_processed):
    st.set_page_config(page_title="ESG Analytics Platform", layout="wide")

    st.title("🌱 ESG Analytics Platform")
    st.sidebar.header("Filters")

    # Filters
    company_filter = st.sidebar.multiselect("Company", df_processed['company_name'].unique(),
                                         default=df_processed['company_name'].unique())
    year_filter = st.sidebar.multiselect("Year", df_processed['year'].unique(),
                                      default=df_processed['year'].unique())
    department_filter = st.sidebar.multiselect("Department", df_processed['department'].unique(),
                                            default=df_processed['department'].unique())

    # Apply filters
    filtered_df = df_processed[
        (df_processed['company_name'].isin(company_filter)) &
        (df_processed['year'].isin(year_filter)) &
        (df_processed['department'].isin(department_filter))
    ]

    # KPI Cards
    st.header("Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        avg_esg = filtered_df['calculated_esg_score'].mean()
        st.metric("Average ESG Score", f"{avg_esg:.1f}")

    with col2:
        avg_renewable = filtered_df['renewable_energy_share_pct'].mean()
        st.metric("Renewable Energy %", f"{avg_renewable:.1f}%")

    with col3:
        avg_diversity = filtered_df['female_pct'].mean()
        st.metric("Gender Diversity", f"{avg_diversity:.1f}%")

    with col4:
        total_emissions = filtered_df['total_emissions'].sum()
        st.metric("Total Emissions", f"{total_emissions:,.0f} tCO2e")

    # Charts
    st.header("Performance Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # ESG Trend
        trend_data = filtered_df.groupby(['year', 'quarter', 'company_name'])['calculated_esg_score'].mean().reset_index()
        fig_trend = px.line(trend_data, x='quarter', y='calculated_esg_score', color='company_name',
                          title='ESG Score Trend by Quarter')
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        # Emissions by Scope
        emissions_data = filtered_df.groupby('company_name')[['scope1_emissions_tco2e', 'scope2_emissions_tco2e', 'scope3_emissions_tco2e']].sum().reset_index()
        fig_emissions = px.bar(emissions_data, x='company_name',
                             y=['scope1_emissions_tco2e', 'scope2_emissions_tco2e', 'scope3_emissions_tco2e'],
                             title='Emissions by Scope and Company')
        st.plotly_chart(fig_emissions, use_container_width=True)

    # Detailed Analysis
    st.header("Detailed Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # Department Performance
        dept_performance = filtered_df.groupby(['company_name', 'department'])['calculated_esg_score'].mean().reset_index()
        fig_dept = px.box(dept_performance, x='company_name', y='calculated_esg_score', color='department',
                         title='ESG Score Distribution by Department')
        st.plotly_chart(fig_dept, use_container_width=True)

    with col2:
        # Regional Analysis
        region_performance = filtered_df.groupby(['company_name', 'region'])['calculated_esg_score'].mean().reset_index()
        fig_region = px.bar(region_performance, x='company_name', y='calculated_esg_score', color='region',
                           title='ESG Performance by Region', barmode='group')
        st.plotly_chart(fig_region, use_container_width=True)


    # Data Export
    st.sidebar.header("Data Export")
    if st.sidebar.button("Generate ESG Report"):
        report_data = filtered_df.groupby('company_name').agg({
            'calculated_esg_score': 'mean',
            'renewable_energy_share_pct': 'mean',
            'female_pct': 'mean',
            'total_emissions': 'sum',
            'employee_engagement_score': 'mean',
            'revenue_usd_m': 'sum'
        }).reset_index()

        csv = report_data.to_csv(index=False)
        st.sidebar.download_button(
            label="Download ESG Report (CSV)",
            data=csv,
            file_name="esg_analytics_report.csv",
            mime="text/csv"
        )


# Run the Streamlit app
create_streamlit_app(df_processed)

print("\nESG Analytics Platform is ready!")
print("To run the Streamlit app, uncomment the last lines and run: streamlit run script_name.py")