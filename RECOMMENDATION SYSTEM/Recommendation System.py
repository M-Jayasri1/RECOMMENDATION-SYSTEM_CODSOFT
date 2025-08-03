from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

books = [
    {"title": "The Silent Patient", "genre": "Thriller psychology mystery"},
    {"title": "Atomic Habits", "genre": "Self-help motivation productivity"},
    {"title": "Rich Dad Poor Dad", "genre": "Finance investment self-help"},
    {"title": "The Alchemist", "genre": "Fiction dream motivation inspiration"},
    {"title": "1984", "genre": "Dystopia politics surveillance fiction"},
]

def recommend_books(user_input):
    titles = [book["title"] for book in books]
    genres = [book["genre"] for book in books]

    genres.append(user_input)
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(genres)

    cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    scores = list(enumerate(cosine_similarities[0]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended books:")
    for idx, score in scores[:3]:
        print(f"- {titles[idx]} (Score: {score:.2f})")

if __name__ == '__main__':
    print("Enter your interests (e.g., finance, motivation, fiction):")
    user_interest = input(">> ")
    recommend_books(user_interest)
