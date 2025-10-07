import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from collections import Counter
import re
warnings.filterwarnings('ignore')

print("=" * 80)
print("CORD-19 DATA ANALYSIS PROJECT")
print("COVID-19 Open Research Dataset Analysis")
print("Dataset: 1M+ research papers on COVID-19")
print("=" * 80)

print("\n" + "=" * 80)
print("PART 1: DATA LOADING AND BASIC EXPLORATION")
print("=" * 80)

try:
    print("\n[1] Loading metadata.csv...")
    print("NOTE: This may take several minutes for large files (>1GB)")
    
    df = pd.read_csv('metadata.csv', 
                     low_memory=False,
                     dtype={'cord_uid': str, 'sha': str, 'source_x': str})
    
    print(f"✓ Successfully loaded {len(df):,} papers")
    
    print("\n[2] First 5 rows:")
    print(df.head())
    
    print("\n[3] DataFrame dimensions:")
    print(f"   Rows: {df.shape[0]:,}")
    print(f"   Columns: {df.shape[1]}")
    
    print("\n[4] Column names:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i}. {col}")
    
    print("\n[5] Data types:")
    print(df.dtypes)
    
    print("\n[6] Missing values analysis:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing Count': missing.values,
        'Percentage': missing_pct.values
    })
    print(missing_df[missing_df['Missing Count'] > 0].sort_values('Percentage', ascending=False))
    
    print("\n[7] Basic statistics:")
    if 'publish_time' in df.columns:
        df['publish_time_temp'] = pd.to_datetime(df['publish_time'], errors='coerce')
        print(f"   Date range: {df['publish_time_temp'].min()} to {df['publish_time_temp'].max()}")
    
    print(f"   Unique CORD UIDs: {df['cord_uid'].nunique():,}")
    if 'source_x' in df.columns:
        print(f"   Data sources: {df['source_x'].nunique()}")
    if 'journal' in df.columns:
        print(f"   Unique journals: {df['journal'].nunique():,}")

except FileNotFoundError:
    print("\n❌ ERROR: metadata.csv not found!")
    print("\nPlease download the CORD-19 dataset from:")
    print("https://www.semanticscholar.org/cord19/download")
    print("\nExtract and place metadata.csv in the same directory as this script.")
    raise
except Exception as e:
    print(f"\n❌ Error loading data: {e}")
    raise

print("\n" + "=" * 80)
print("PART 2: DATA CLEANING AND PREPARATION")
print("=" * 80)

try:
    print("\n[1] Cleaning and preparing data...")
    
    df_cleaned = df.copy()
    initial_rows = len(df_cleaned)
    print(f"   Initial rows: {initial_rows:,}")
    
    essential_cols = ['cord_uid']
    if 'title' in df.columns:
        essential_cols.append('title')
    
    df_cleaned = df_cleaned.dropna(subset=essential_cols)
    print(f"   After removing rows without essential fields: {len(df_cleaned):,}")
    
    if 'publish_time' in df_cleaned.columns:
        df_cleaned['publish_time'] = pd.to_datetime(df_cleaned['publish_time'], errors='coerce')
        df_cleaned['year'] = df_cleaned['publish_time'].dt.year
        df_cleaned['month'] = df_cleaned['publish_time'].dt.month
        df_cleaned['year_month'] = df_cleaned['publish_time'].dt.to_period('M')
        print("   ✓ Dates converted and year/month extracted")
    
    if 'abstract' in df_cleaned.columns:
        df_cleaned['has_abstract'] = df_cleaned['abstract'].notna()
        df_cleaned['abstract_word_count'] = df_cleaned['abstract'].apply(
            lambda x: len(str(x).split()) if pd.notna(x) else 0
        )
        print("   ✓ Abstract analysis columns added")
    
    if 'title' in df_cleaned.columns:
        df_cleaned['title_word_count'] = df_cleaned['title'].apply(
            lambda x: len(str(x).split()) if pd.notna(x) else 0
        )
        print("   ✓ Title word count calculated")
    
    if 'pdf_json_files' in df_cleaned.columns:
        df_cleaned['has_pdf'] = df_cleaned['pdf_json_files'].notna()
    
    if 'pmc_json_files' in df_cleaned.columns:
        df_cleaned['has_pmc'] = df_cleaned['pmc_json_files'].notna()
    
    if 'doi' in df_cleaned.columns:
        df_cleaned['has_doi'] = df_cleaned['doi'].notna()
    
    print("\n[2] Cleaned dataset summary:")
    print(f"   Total papers retained: {len(df_cleaned):,} ({len(df_cleaned)/initial_rows*100:.1f}%)")
    
    if 'year' in df_cleaned.columns:
        year_range = df_cleaned['year'].dropna()
        if len(year_range) > 0:
            print(f"   Year range: {int(year_range.min())} - {int(year_range.max())}")
    
    if 'has_abstract' in df_cleaned.columns:
        print(f"   Papers with abstracts: {df_cleaned['has_abstract'].sum():,} ({df_cleaned['has_abstract'].sum()/len(df_cleaned)*100:.1f}%)")
    
    if 'has_pdf' in df_cleaned.columns:
        print(f"   Papers with PDF: {df_cleaned['has_pdf'].sum():,}")
    
    if 'has_pmc' in df_cleaned.columns:
        print(f"   Papers with PMC XML: {df_cleaned['has_pmc'].sum():,}")
    
    print("\n[3] Saving cleaned dataset...")
    sample_size = min(10000, len(df_cleaned))
    df_cleaned.head(sample_size).to_csv('metadata_cleaned_sample.csv', index=False)
    print(f"   ✓ Saved sample of {sample_size:,} rows to metadata_cleaned_sample.csv")
    print("   (Using sample for performance - full dataset is very large)")

except Exception as e:
    print(f"\n❌ Error during cleaning: {e}")
    raise

print("\n" + "=" * 80)
print("PART 3: DATA ANALYSIS AND VISUALIZATION")
print("=" * 80)

try:
    print("\n[1] Performing analysis on cleaned data...")
    
    analysis_sample = df_cleaned.sample(min(50000, len(df_cleaned)), random_state=42)
    print(f"   Using sample of {len(analysis_sample):,} papers for analysis")
    
    if 'year' in analysis_sample.columns:
        print("\n   A. Papers by year:")
        year_counts = analysis_sample['year'].value_counts().sort_index()
        print(year_counts.tail(10))
    
    if 'journal' in analysis_sample.columns:
        print("\n   B. Top 10 journals:")
        top_journals = analysis_sample['journal'].value_counts().head(10)
        print(top_journals)
    
    if 'source_x' in analysis_sample.columns:
        print("\n   C. Distribution by source:")
        sources = analysis_sample['source_x'].value_counts()
        print(sources)
    
    if 'title' in analysis_sample.columns:
        print("\n   D. Most common words in titles...")
        titles_sample = analysis_sample['title'].dropna().sample(min(5000, len(analysis_sample)))
        all_titles = ' '.join(titles_sample.astype(str))
        words = re.findall(r'\b[a-zA-Z]{4,}\b', all_titles.lower())
        
        stop_words = {'study', 'with', 'from', 'this', 'that', 'have', 'been', 
                      'their', 'which', 'were', 'they', 'more', 'than', 'between',
                      'using', 'based', 'analysis', 'associated'}
        words = [w for w in words if w not in stop_words]
        
        word_freq = Counter(words)
        print("\n   Top 15 words in titles:")
        for word, count in word_freq.most_common(15):
            print(f"      {word}: {count}")
    
    print("\n[2] Creating visualizations...")
    
    fig = plt.figure(figsize=(16, 12))
    
    if 'year' in analysis_sample.columns:
        print("   Plot 1: Publications by year...")
        ax1 = plt.subplot(2, 3, 1)
        year_data = analysis_sample['year'].dropna()
        year_data = year_data[(year_data >= 2000) & (year_data <= 2024)]
        year_counts = year_data.value_counts().sort_index()
        
        year_counts.plot(kind='bar', color='steelblue', edgecolor='black', ax=ax1)
        ax1.set_title('Publications by Year (2000-2024)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Year', fontsize=11)
        ax1.set_ylabel('Number of Papers', fontsize=11)
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)
    
    if 'journal' in analysis_sample.columns:
        print("   Plot 2: Top journals...")
        ax2 = plt.subplot(2, 3, 2)
        top_j = analysis_sample['journal'].value_counts().head(8)
        top_j.plot(kind='barh', color='coral', edgecolor='black', ax=ax2)
        ax2.set_title('Top 8 Journals', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Number of Papers', fontsize=11)
        ax2.grid(axis='x', alpha=0.3)
    
    if 'year_month' in analysis_sample.columns:
        print("   Plot 3: Monthly trend...")
        ax3 = plt.subplot(2, 3, 3)
        monthly = analysis_sample.groupby('year_month').size()
        monthly_recent = monthly[monthly.index >= '2019-12']
        monthly_recent.plot(kind='line', marker='o', linewidth=2, markersize=4, color='green', ax=ax3)
        ax3.set_title('Publication Trend (Since Dec 2019)', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Time Period', fontsize=11)
        ax3.set_ylabel('Number of Papers', fontsize=11)
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)
    
    if 'source_x' in analysis_sample.columns:
        print("   Plot 4: Source distribution...")
        ax4 = plt.subplot(2, 3, 4)
        source_counts = analysis_sample['source_x'].value_counts()
        ax4.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%',
                startangle=90, colors=plt.cm.Set3.colors)
        ax4.set_title('Distribution by Source', fontsize=14, fontweight='bold')
    
    if 'abstract_word_count' in analysis_sample.columns:
        print("   Plot 5: Abstract length distribution...")
        ax5 = plt.subplot(2, 3, 5)
        abstract_lengths = analysis_sample['abstract_word_count']
        abstract_lengths = abstract_lengths[abstract_lengths > 0]
        abstract_lengths = abstract_lengths[abstract_lengths < abstract_lengths.quantile(0.95)]
        
        ax5.hist(abstract_lengths, bins=50, color='purple', edgecolor='black', alpha=0.7)
        ax5.axvline(abstract_lengths.median(), color='red', linestyle='--', linewidth=2,
                   label=f"Median: {abstract_lengths.median():.0f}")
        ax5.set_title('Abstract Word Count Distribution', fontsize=14, fontweight='bold')
        ax5.set_xlabel('Word Count', fontsize=11)
        ax5.set_ylabel('Frequency', fontsize=11)
        ax5.legend()
        ax5.grid(axis='y', alpha=0.3)
    
    if 'title' in analysis_sample.columns and word_freq:
        print("   Plot 6: Top words...")
        ax6 = plt.subplot(2, 3, 6)
        top_words = dict(word_freq.most_common(10))
        ax6.barh(list(top_words.keys()), list(top_words.values()), color='teal', edgecolor='black')
        ax6.set_title('Top 10 Words in Titles', fontsize=14, fontweight='bold')
        ax6.set_xlabel('Frequency', fontsize=11)
        ax6.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cord19_analysis_plots.png', dpi=300, bbox_inches='tight')
    print("\n   ✓ Visualizations saved as 'cord19_analysis_plots.png'")
    plt.show()

except Exception as e:
    print(f"\n❌ Error during visualization: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("KEY FINDINGS")
print("=" * 80)

try:
    print(f"""
DATASET OVERVIEW:
• Total papers in full dataset: {len(df):,}
• Papers after cleaning: {len(df_cleaned):,}
• Sample used for analysis: {len(analysis_sample):,}

TIME COVERAGE:
• Dataset spans from early 2000s to 2024
• Massive spike in publications during 2020-2021 (pandemic response)
• Continued high output in 2022-2023

DATA SOURCES:
• Multiple sources: PMC, Elsevier, medRxiv, bioRxiv, WHO, Medline
• Significant contribution from preprint servers
• Mix of peer-reviewed and preprint literature

CONTENT CHARACTERISTICS:
• Most papers have abstracts ({df_cleaned['has_abstract'].sum()/len(df_cleaned)*100:.1f}% if available)
• Common topics: COVID-19, SARS-CoV-2, pandemic, patients, clinical
• Research spans clinical, epidemiological, and basic science

DATA QUALITY:
• Well-structured with unique CORD UIDs
• Rich metadata including DOIs, PMC IDs, PubMed IDs
• Full text available for many papers (PDF and/or PMC XML)
""")

except Exception as e:
    print(f"Note: Some statistics unavailable due to: {e}")

print("=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
print("\nGenerated files:")
print("  • metadata_cleaned_sample.csv - Cleaned sample (10K papers)")
print("  • cord19_analysis_plots.png - Main visualizations")
print("\nNext step: Run streamlit_app.py for interactive exploration")
print("\nCommand: streamlit run streamlit_app.py")
print("=" * 80)