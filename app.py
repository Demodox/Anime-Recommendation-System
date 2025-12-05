import streamlit as st
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Page Configuration
st.set_page_config(page_title="Anime Recommender", layout="wide")

# S1: Load data
@st.cache_data 

def load_data():
    # Load dataset
    anime_data = pd.read_csv("anime.csv")
    
    # Fill missing genre values with empty strings 
    anime_data['genre'] = anime_data['genre'].fillna('')
    
    # Drop rows where rating is missing
    anime_data = anime_data.dropna(subset=['rating'])
    
    # Convert rating to a number  
    anime_data['rating'] = anime_data['rating'].astype(float)
    
    return anime_data

# Load the data
df = load_data()

#  S2: BUILD THE AI MODELS


df_popular = df.sort_values(by='members', ascending=False).head(5000).reset_index(drop=True)

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df_popular['genre'])

# Compute similarity scores 
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Create a reverse mapping of indices and anime titles
indices = pd.Series(df_popular.index, index=df_popular['name']).drop_duplicates()


#Function
def get_recommendations_by_name(title, cosine_sim=cosine_sim):
    """
    Finds anime similar to the given title based on Genre similarity.
    """
    
    all_titles = df_popular['name'].tolist()

    # Find the closest match 
    find_close_match = difflib.get_close_matches(title, all_titles, n=1)
    
    if not find_close_match:
        return "Not Found"
    
    found_title = find_close_match[0]
    
    # Get index of the anime that matches the title
    idx = indices[found_title]

    # Get similarity scores of all anime with that anime
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort anime based on the similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get scores of 10 most similar anime 
    sim_scores = sim_scores[1:11]
    
    # Get anime indices
    anime_indices = [i[0] for i in sim_scores]

    # Return top 10 similar anime
    return df_popular.iloc[anime_indices][['name', 'genre', 'rating']], found_title

# Streamlit App

st.title("🎬 Anime Recommendation System")
st.markdown("Discover your next favorite anime using AI!")

# Sidebar Menu
menu = ["Top Rated Anime", "Genre Based Recommendation", "Recommend Similar Anime"]
choice = st.sidebar.selectbox("Select Feature", menu)

# Feature 1: Top Rated Anime 
if choice == "Top Rated Anime":
    st.header("🏆 Top Rated Anime")
    st.write("These are the highest-rated anime with a strong community following.")
     
    top_anime = df[df['members'] > 500].sort_values(by='rating', ascending=False).head(20)
    
    # Display 
    st.table(top_anime[['name', 'rating', 'genre', 'type']].reset_index(drop=True))

#Feature 2: Genre Based 
elif choice == "Genre Based Recommendation":
    st.header("🎭 Find Anime by Genre")

    # Get all unique genres
    all_genres = set()
    for genre_string in df['genre']:
        if genre_string:
            genres = genre_string.split(', ')
            for g in genres:
                all_genres.add(g)
    
    
    selected_genres = st.multiselect("Select Genres (you can choose multiple)", sorted(list(all_genres)))
    
    if st.button("Find Anime"):
        if selected_genres:
            
            filtered_df = df[df['genre'].apply(lambda x: all(g in x for g in selected_genres))]
            
            filtered_df = filtered_df.sort_values(by='rating', ascending=False)
            
            if not filtered_df.empty:
                st.success(f"Found {len(filtered_df)} anime matching your criteria!")
                st.dataframe(filtered_df[['name', 'rating', 'genre', 'episodes']].head(20))
            else:
                st.warning("No anime found with that exact combination of genres.")
        else:
            st.error("Please select at least one genre.")

# Feature 3: Recommend Similar Anime 
elif choice == "Recommend Similar Anime":
    st.header("🔍 Search for Similar Anime")
    st.write("Type in an anime name, and we will find others with similar story/genre.")
    
    user_input = st.text_input("Enter Anime Name (e.g., Naruto, One Punch Man)")
    
    if st.button("Get Recommendations"):
        if user_input:
            result = get_recommendations_by_name(user_input)
            
            if isinstance(result, str) and result == "Not Found":
                st.error("Anime not found in our database. Please try a different name!")
            else:
                recommendations, found_name = result
                st.info(f"Showing recommendations based on: **{found_name}**")
                
                # Display cards for results
                for index, row in recommendations.iterrows():
                    with st.expander(f"{row['name']} (Rating: {row['rating']})"):
                        st.write(f"**Genre:** {row['genre']}")
                        st.write("Description/details would go here.")
        else:
            st.warning("Please enter an anime name.")