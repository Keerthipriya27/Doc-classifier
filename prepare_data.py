"""
Data preparation script to load and format analysis data.
"""

import pandas as pd
import os
from pathlib import Path

def prepare_datasets():
    """Load and prepare all datasets from the analysis data folder."""
    
    analysis_dir = "analysis data"
    output_path = "data/training_data.csv"
    
    dfs = []
    
    # Load train.csv
    print("Loading train.csv...")
    try:
        df_train = pd.read_csv(os.path.join(analysis_dir, "train.csv"))
        # Keep only text and sentiment columns
        df_train = df_train[['text', 'sentiment']].rename(columns={'sentiment': 'label'})
        print(f"  ✓ Loaded {len(df_train)} records")
        dfs.append(df_train)
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Load test.csv
    print("Loading test.csv...")
    try:
        df_test = pd.read_csv(os.path.join(analysis_dir, "test.csv"))
        # Keep only text and sentiment columns
        df_test = df_test[['text', 'sentiment']].rename(columns={'sentiment': 'label'})
        print(f"  ✓ Loaded {len(df_test)} records")
        dfs.append(df_test)
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Load testdata.manual.2009.06.14.csv (different format)
    print("Loading testdata.manual.2009.06.14.csv...")
    try:
        df_manual = pd.read_csv(os.path.join(analysis_dir, "testdata.manual.2009.06.14.csv"), 
                               header=None, encoding='latin1')
        # Format: sentiment, id, date, subject, username, tweet
        df_manual = df_manual[[4, 5]]  # Get tweet (col 5) and sentiment (col 0)
        df_manual.columns = ['text', 'label']
        # Convert sentiment codes: 0=negative, 2=neutral, 4=positive
        sentiment_map = {0: 'negative', 2: 'neutral', 4: 'positive'}
        
        # Fix the column assignment - need to get the right columns
        df_manual_fixed = pd.read_csv(os.path.join(analysis_dir, "testdata.manual.2009.06.14.csv"), 
                                     header=None, encoding='latin1')
        df_manual_fixed['text'] = df_manual_fixed[5]
        df_manual_fixed['label'] = df_manual_fixed[0].map(sentiment_map)
        df_manual_fixed = df_manual_fixed[['text', 'label']].dropna()
        print(f"  ✓ Loaded {len(df_manual_fixed)} records")
        dfs.append(df_manual_fixed)
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Combine all datasets
    import pandas as pd
    import os


    def prepare_datasets(include_large=True, sample_large=None, max_large_rows=None):
        """Load and prepare all datasets from the analysis data folder.

        Args:
            include_large (bool): Whether to include the large Sentiment140 file
            sample_large (int or float or None): If int, take that many rows from large file;
                if float in (0,1), sample fraction; if None, load all (may be large).
            max_large_rows (int or None): maximum rows to read from the large file (overrides sample_large if set)
        """
        analysis_dir = "analysis data"
        output_path = "data/training_data.csv"

        dfs = []

        # Helper to safely load CSVs and normalize columns
        def _load_csv(path, text_col_candidates=None, label_col_candidates=None, **kwargs):
            try:
                df = pd.read_csv(path, **kwargs)
            except Exception as e:
                print(f"  ✗ Failed to read {path}: {e}")
                return None

            # Find text column
            text_col = None
            for c in (text_col_candidates or []):
                if c in df.columns:
                    text_col = c
                    break

            # Find label column
            label_col = None
            for c in (label_col_candidates or []):
                if c in df.columns:
                    label_col = c
                    break

            if text_col is None or label_col is None:
                # Try common names
                for c in ['text', 'tweet', 'selected_text']:
                    if c in df.columns and text_col is None:
                        text_col = c
                for c in ['label', 'sentiment', 'sentiment_label']:
                    if c in df.columns and label_col is None:
                        label_col = c

            if text_col is None or label_col is None:
                print(f"  ✗ Could not find text/label columns in {path}. Columns: {list(df.columns)[:10]}")
                return None

            df = df[[text_col, label_col]].rename(columns={text_col: 'text', label_col: 'label'})
            return df

        print("Loading train.csv...")
        df_train = _load_csv(os.path.join(analysis_dir, 'train.csv'), text_col_candidates=['text'], label_col_candidates=['sentiment'])
        if df_train is not None:
            dfs.append(df_train)
            print(f"  ✓ Loaded {len(df_train)} records from train.csv")

        print("Loading test.csv...")
        df_test = _load_csv(os.path.join(analysis_dir, 'test.csv'), text_col_candidates=['text'], label_col_candidates=['sentiment'])
        if df_test is not None:
            dfs.append(df_test)
            print(f"  ✓ Loaded {len(df_test)} records from test.csv")

        # Load manual test file which uses sentiment codes in column 0 and text in column 5
        manual_path = os.path.join(analysis_dir, 'testdata.manual.2009.06.14.csv')
        if os.path.exists(manual_path):
            print("Loading testdata.manual.2009.06.14.csv...")
            try:
                df_manual = pd.read_csv(manual_path, header=None, encoding='latin1')
                # sentiment code in col 0, text in col 5
                sentiment_map = {0: 'negative', 2: 'neutral', 4: 'positive'}
                if 5 in df_manual.columns and 0 in df_manual.columns:
                    df_manual = df_manual[[5, 0]]
                    df_manual.columns = ['text', 'label_code']
                    df_manual['label'] = df_manual['label_code'].map(sentiment_map)
                    df_manual = df_manual[['text', 'label']].dropna()
                    dfs.append(df_manual)
                    print(f"  ✓ Loaded {len(df_manual)} records from manual test file")
                else:
                    print("  ✗ Unexpected column layout in manual test file")
            except Exception as e:
                print(f"  ✗ Error reading manual test file: {e}")

        # Optionally include the large Sentiment140 dataset
        large_path = os.path.join(analysis_dir, 'training.1600000.processed.noemoticon.csv')
        if include_large and os.path.exists(large_path):
            print("Loading large training file (streaming)...")
            # Sentiment140 format: sentiment, id, date, query, user, text
            names = ['sentiment', 'id', 'date', 'query', 'user', 'text']
            usecols = ['sentiment', 'text']
            reader = pd.read_csv(large_path, names=names, usecols=usecols, header=None, encoding='latin1', chunksize=200000)
            sentiment_map = {0: 'negative', 2: 'neutral', 4: 'positive'}
            large_parts = []
            rows_loaded = 0
            for chunk in reader:
                chunk['label'] = chunk['sentiment'].map(sentiment_map)
                chunk = chunk[['text', 'label']].dropna()
                if isinstance(sample_large, int):
                    # If requested exact sample size, sample from the chunk
                    if len(large_parts) == 0 and sample_large <= len(chunk):
                        large_parts.append(chunk.sample(n=sample_large, random_state=42))
                        rows_loaded += sample_large
                    elif rows_loaded < sample_large:
                        need = sample_large - rows_loaded
                        take = min(need, len(chunk))
                        large_parts.append(chunk.sample(n=take, random_state=42))
                        rows_loaded += take
                    else:
                        pass
                elif isinstance(sample_large, float) and 0 < sample_large < 1:
                    large_parts.append(chunk.sample(frac=sample_large, random_state=42))
                    rows_loaded += int(len(chunk) * sample_large)
                else:
                    large_parts.append(chunk)
                    rows_loaded += len(chunk)

                if max_large_rows is not None and rows_loaded >= max_large_rows:
                    break

            if large_parts:
                df_large = pd.concat(large_parts, ignore_index=True)
                dfs.append(df_large)
                print(f"  ✓ Loaded approx {len(df_large)} records from large file (include_large={include_large})")
            else:
                print("  ✗ No data loaded from large file")

        # Combine all loaded parts
        if not dfs:
            raise RuntimeError('No datasets were loaded. Check analysis data folder.')

        print('\nCombining datasets...')
        df_combined = pd.concat(dfs, ignore_index=True)

        # Clean data
        df_combined['text'] = df_combined['text'].astype(str).str.strip()
        df_combined = df_combined.dropna()
        df_combined = df_combined[df_combined['text'].str.len() > 0]
        df_combined = df_combined.drop_duplicates(subset=['text'])

        print(f"Total records after combine: {len(df_combined)}")
        print(f"Label distribution:\n{df_combined['label'].value_counts()}\n")

        # Save to training_data.csv
        os.makedirs('data', exist_ok=True)
        df_combined.to_csv(output_path, index=False, quotechar='"')
        print(f"✓ Combined dataset saved to {output_path}")

        return df_combined


    if __name__ == '__main__':
        # Default: include the large Sentiment140 file but only sample up to 100k rows to avoid memory issues
        try:
            prepare_datasets(include_large=True, sample_large=None, max_large_rows=100000)
        except Exception as e:
            print(f"Error while preparing datasets: {e}")
