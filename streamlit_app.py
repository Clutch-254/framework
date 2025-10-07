import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import re

st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🦠 CORD-19 Data Explorer")
st.markdown("### Interactive exploration of 1M+ COVID-19 research papers")
st.markdown("**Dataset:** COVID-19 Open Research Dataset (CORD-19)")
st.markdown("---")

@st.cache_data
def load_data():
    try:
        st.info("Loading sample dataset... (Full dataset is 1M+ rows)")
        df = pd.read_csv('metadata_cleaned_sample.csv', low_memory=False)
        
        if 'publish_time' in df.columns:
            df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
            df['year'] = df['publish_time'].dt.year
            df['month'] = df['publish_time'].dt.month
            df['year_month'] = df['publish_time'].dt.to_period('M')
        
        return df
    except FileNotFoundError:
        try:
            st.warning("Sample file not found. Attempting to load full metadata.csv...")
            df = pd.read_csv('metadata.csv', low_memory=False, nrows=20000)
            df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
            df['year'] = df['publish_time'].dt.year
            df['month'] = df['publish_time'].dt.month
            return df
        except:
            return None

df = load_data()

if df is not None:
    
    st.sidebar.header("🎛️ Filter Options")
    
    st.sidebar.info(f"Working with {len(df):,} papers")
    
    if 'year' in df.columns:
        year_data = df['year'].dropna()
        year_data = year_data[(year_data >= 2000) & (year_data <= 2024)]
        if len(year_data) > 0:
            min_year = int(year_data.min())
            max_year = int(year_data.max())
            year_range = st.sidebar.slider(
                "Select Year Range",
                min_year,
                max_year,
                (max(min_year, 2019), max_year)
            )
        else:
            year_range = (2019, 2024)
    else:
        year_range = None
    
    if 'journal' in df.columns:
        top_journals = ['All Journals'] + df['journal'].value_counts().head(20).index.tolist()
        selected_journal = st.sidebar.selectbox("Select Journal", top_journals)
    else:
        selected_journal = 'All Journals'
    
    if 'source_x' in df.columns:
        all_sources = ['All Sources'] + sorted(df['source_x'].dropna().unique().tolist())
        selected_source = st.sidebar.selectbox("Select Source", all_sources)
    else:
        selected_source = 'All Sources'
    
    show_with_abstract = st.sidebar.checkbox("Show papers with abstracts only", value=False)
    show_with_fulltext = st.sidebar.checkbox("Show papers with full text only", value=False)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **About CORD-19:**
    
    COVID-19 Open Research Dataset containing 1M+ scholarly articles about COVID-19 and related coronaviruses.
    
    **Data Source:**  
    Allen Institute for AI & Partners
    
    **Last Updated:** June 2022
    """)
    
    df_filtered = df.copy()
    
    if year_range and 'year' in df.columns:
        df_filtered = df_filtered[
            (df_filtered['year'] >= year_range[0]) & 
            (df_filtered['year'] <= year_range[1])
        ]
    
    if selected_journal != 'All Journals' and 'journal' in df.columns:
        df_filtered = df_filtered[df_filtered['journal'] == selected_journal]
    
    if selected_source != 'All Sources' and 'source_x' in df.columns:
        df_filtered = df_filtered[df_filtered['source_x'] == selected_source]
    
    if show_with_abstract and 'abstract' in df.columns:
        df_filtered = df_filtered[df_filtered['abstract'].notna()]
    
    if show_with_fulltext:
        if 'pdf_json_files' in df.columns:
            df_filtered = df_filtered[df_filtered['pdf_json_files'].notna()]
        elif 'pmc_json_files' in df.columns:
            df_filtered = df_filtered[df_filtered['pmc_json_files'].notna()]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📄 Filtered Papers",
            value=f"{len(df_filtered):,}",
            delta=f"{((len(df_filtered)/len(df)*100)-100):.1f}%" if len(df_filtered) != len(df) else None
        )
    
    with col2:
        if 'journal' in df_filtered.columns:
            unique_journals = df_filtered['journal'].nunique()
            st.metric(label="📚 Journals", value=f"{unique_journals}")
        else:
            st.metric(label="📚 Journals", value="N/A")
    
    with col3:
        if 'year' in df_filtered.columns:
            year_min = int(df_filtered['year'].min()) if not df_filtered['year'].isna().all() else 0
            year_max = int(df_filtered['year'].max()) if not df_filtered['year'].isna().all() else 0
            st.metric(label="📅 Year Range", value=f"{year_min}-{year_max}")
        else:
            st.metric(label="📅 Year Range", value="N/A")
    
    with col4:
        if 'abstract' in df_filtered.columns:
            with_abstract = df_filtered['abstract'].notna().sum()
            pct = (with_abstract / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
            st.metric(label="📝 With Abstract", value=f"{pct:.1f}%")
        else:
            st.metric(label="📝 With Abstract", value="N/A")
    
    st.markdown("---")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Trends", "🔍 Browse Data", "💡 Insights"])
    
    with tab1:
        st.subheader("Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'year' in df_filtered.columns:
                st.markdown("#### Publications by Year")
                year_counts = df_filtered['year'].value_counts().sort_index()
                year_counts = year_counts[year_counts.index >= 2000]
                
                fig1, ax1 = plt.subplots(figsize=(10, 6))
                ax1.bar(year_counts.index, year_counts.values, color='steelblue', edgecolor='black')
                ax1.set_xlabel('Year', fontsize=12)
                ax1.set_ylabel('Number of Papers', fontsize=12)
                ax1.set_title('Publications by Year', fontsize=14, fontweight='bold')
                ax1.grid(axis='y', alpha=0.3)
                plt.xticks(rotation=45)
                st.pyplot(fig1)
        
        with col2:
            if 'journal' in df_filtered.columns:
                st.markdown("#### Top 10 Journals")
                top_journals = df_filtered['journal'].value_counts().head(10)
                
                fig2, ax2 = plt.subplots(figsize=(10, 6))
                ax2.barh(top_journals.index, top_journals.values, color='coral', edgecolor='black')
                ax2.set_xlabel('Number of Papers', fontsize=12)
                ax2.set_ylabel('Journal', fontsize=12)
                ax2.set_title('Top 10 Journals', fontsize=14, fontweight='bold')
                ax2.grid(axis='x', alpha=0.3)
                st.pyplot(fig2)
        
        st.markdown("---")
        
        col3, col4 = st.columns(2)
        
        with col3:
            if 'source_x' in df_filtered.columns:
                st.markdown("#### Distribution by Source")
                source_counts = df_filtered['source_x'].value_counts()
                
                fig3, ax3 = plt.subplots(figsize=(8, 8))
                ax3.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%',
                        startangle=90, colors=plt.cm.Set3.colors)
                ax3.set_title('Papers by Source', fontsize=14, fontweight='bold')
                st.pyplot(fig3)
        
        with col4:
            if 'abstract' in df_filtered.columns:
                st.markdown("#### Data Availability")
                
                availability_data = {
                    'Has Abstract': df_filtered['abstract'].notna().sum(),
                    'No Abstract': df_filtered['abstract'].isna().sum()
                }
                
                if 'pdf_json_files' in df_filtered.columns:
                    availability_data['Has PDF'] = df_filtered['pdf_json_files'].notna().sum()
                
                if 'pmc_json_files' in df_filtered.columns:
                    availability_data['Has PMC XML'] = df_filtered['pmc_json_files'].notna().sum()
                
                fig4, ax4 = plt.subplots(figsize=(8, 8))
                ax4.bar(availability_data.keys(), availability_data.values(), 
                       color=['green', 'orange', 'blue', 'purple'][:len(availability_data)],
                       edgecolor='black')
                ax4.set_ylabel('Number of Papers', fontsize=12)
                ax4.set_title('Data Availability', fontsize=14, fontweight='bold')
                ax4.tick_params(axis='x', rotation=45)
                ax4.grid(axis='y', alpha=0.3)
                st.pyplot(fig4)
    
    with tab2:
        st.subheader("Publication Trends Over Time")
        
        if 'year_month' in df_filtered.columns:
            monthly_counts = df_filtered.groupby('year_month').size()
            monthly_counts = monthly_counts[monthly_counts.index >= '2019-01']
            
            fig5, ax5 = plt.subplots(figsize=(14, 6))
            monthly_counts.plot(kind='line', marker='o', linewidth=2, markersize=4, 
                               color='green', ax=ax5)
            ax5.set_xlabel('Time Period', fontsize=12)
            ax5.set_ylabel('Number of Papers', fontsize=12)
            ax5.set_title('Publication Trend (2019-Present)', fontsize=14, fontweight='bold')
            ax5.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig5)
            
            st.markdown("---")
            st.markdown("#### Key Observations")
            st.markdown("""
            - **2020 Spike**: Massive increase in COVID-19 research output
            - **Sustained Interest**: Continued high publication rate through 2021-2022
            - **Global Response**: Unprecedented mobilization of scientific community
            """)
    
    with tab3:
        st.subheader("Browse Papers")
        
        num_samples = st.slider("Number of papers to display:", 5, 50, 10)
        
        available_cols = df_filtered.columns.tolist()
        default_cols = ['title', 'journal', 'publish_time', 'authors']
        default_cols = [col for col in default_cols if col in available_cols]
        
        if not default_cols:
            default_cols = available_cols[:4]
        
        display_columns = st.multiselect(
            "Select columns to display:",
            available_cols,
            default=default_cols
        )
        
        if display_columns:
            st.dataframe(
                df_filtered[display_columns].head(num_samples),
                use_container_width=True
            )
        
        st.markdown("---")
        st.markdown("#### Search Papers")
        search_term = st.text_input("Search in titles:")
        
        if search_term and 'title' in df_filtered.columns:
            search_results = df_filtered[
                df_filtered['title'].str.contains(search_term, case=False, na=False)
            ]
            st.write(f"**Found {len(search_results):,} papers matching '{search_term}'**")
            
            if len(search_results) > 0:
                show_cols = ['title', 'journal', 'publish_time']
                show_cols = [col for col in show_cols if col in search_results.columns]
                if 'url' in search_results.columns:
                    show_cols.append('url')
                
                st.dataframe(
                    search_results[show_cols].head(20),
                    use_container_width=True
                )
    
    with tab4:
        st.subheader("Key Insights & Statistics")
        
        st.markdown(f"""
        ### 📊 Dataset Statistics
        
        **Coverage:**
        - Total papers analyzed: **{len(df_filtered):,}**
        - Unique CORD UIDs: **{df_filtered['cord_uid'].nunique():,}** (if available)
        - Time span: **{int(df_filtered['year'].min()) if 'year' in df_filtered.columns else 'N/A'}** - **{int(df_filtered['year'].max()) if 'year' in df_filtered.columns else 'N/A'}**
        
        **Content:**
        - Papers with abstracts: **{(df_filtered['abstract'].notna().sum() / len(df_filtered) * 100):.1f}%** (if available)
        - Papers with DOI: **{(df_filtered['doi'].notna().sum() / len(df_filtered) * 100):.1f}%** (if 'doi' in columns)
        
        **Top Contributors:**
        """)
        
        if 'journal' in df_filtered.columns:
            top_j = df_filtered['journal'].value_counts().head(5)
            st.markdown("**Top 5 Journals:**")
            for idx, (journal, count) in enumerate(top_j.items(), 1):
                st.markdown(f"{idx}. {journal}: **{count:,}** papers")
        
        if 'source_x' in df_filtered.columns:
            st.markdown("\n**Data Sources:**")
            for source, count in df_filtered['source_x'].value_counts().items():
                st.markdown(f"- {source}: **{count:,}** papers")
        
        st.markdown("---")
        
        if 'title' in df_filtered.columns:
            st.markdown("#### 🔤 Most Common Terms in Titles")
            
            with st.spinner("Analyzing title keywords..."):
                sample_titles = df_filtered['title'].dropna().sample(min(5000, len(df_filtered)))
                all_titles = ' '.join(sample_titles.astype(str))
                words = re.findall(r'\b[a-zA-Z]{4,}\b', all_titles.lower())
                
                stop_words = {'study', 'with', 'from', 'this', 'that', 'have', 'been', 
                              'their', 'which', 'were', 'they', 'more', 'than', 'between',
                              'using', 'based', 'analysis', 'associated', 'these', 'disease'}
                words = [w for w in words if w not in stop_words]
                
                word_freq = Counter(words)
                top_words = dict(word_freq.most_common(15))
                
                fig7, ax7 = plt.subplots(figsize=(12, 6))
                ax7.barh(list(top_words.keys()), list(top_words.values()), 
                        color='teal', edgecolor='black')
                ax7.set_xlabel('Frequency', fontsize=12)
                ax7.set_ylabel('Word', fontsize=12)
                ax7.set_title('Top 15 Words in Paper Titles', fontsize=14, fontweight='bold')
                ax7.grid(axis='x', alpha=0.3)
                st.pyplot(fig7)
        
        st.markdown("---")
        
        st.markdown("""
        ### 💡 Key Findings
        
        **Research Landscape:**
        1. **Rapid Response**: The scientific community responded with unprecedented speed to COVID-19
        2. **Open Science**: Significant contribution from preprint servers (medRxiv, bioRxiv)
        3. **Multidisciplinary**: Research spans clinical medicine, epidemiology, virology, and public health
        4. **Global Collaboration**: International authorship and data sharing
        
        **Common Research Topics:**
        - SARS-CoV-2 virology and pathogenesis
        - Clinical manifestations and patient outcomes
        - Epidemiological modeling and transmission dynamics
        - Vaccine development and efficacy
        - Treatment strategies and therapeutics
        - Public health interventions
        
        **Data Quality:**
        - Comprehensive metadata with unique identifiers (CORD UID)
        - Links to original sources (DOI, PMC, PubMed)
        - Full text availability for many papers (PDF and PMC XML)
        - Regular updates maintained by Allen Institute for AI
        
        **Impact:**
        - Over 1 million papers collected
        - Enabled rapid information sharing during pandemic
        - Facilitated meta-analyses and systematic reviews
        - Supported evidence-based policy decisions
        """)

else:
    st.error("❌ Unable to load data")
    st.markdown("""
    ### Instructions:
    
    1. **Download the CORD-19 dataset** from:  
       https://www.semanticscholar.org/cord19/download
    
    2. **Extract the files** and place `metadata.csv` in the same directory as this script
    
    3. **Run the analysis script first**:
       ```bash
       python cord19_analysis.py
       ```
       This will create the sample file needed for this app.
    
    4. **Restart this Streamlit app**
    
    ---
    
    **Alternative:** If you have `metadata.csv` but haven't run the analysis script,
    this app will automatically load the first 20,000 rows for exploration.
    """)

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p><b>CORD-19 Data Explorer</b> | Built with Streamlit & Python</p>
    <p>Dataset: COVID-19 Open Research Dataset (CORD-19)</p>
    <p>Source: Allen Institute for AI & Partners | Last Updated: June 2022</p>
    <p>📊 Analyzing 1M+ scholarly articles on COVID-19 and related coronaviruses</p>
</div>
""", unsafe_allow_html=True)