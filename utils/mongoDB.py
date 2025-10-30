import os
from dotenv import load_dotenv
from pymongo import MongoClient, errors
from datetime import datetime, timedelta # Import timedelta for TTL calculation

load_dotenv()

# --- CACHE CONFIGURATION ---
# Set the maximum age (Time-To-Live) for cached flight data (e.g., 60 minutes)
CACHE_TTL_MINUTES = 5
# ---------------------------

def connect_db():
    """
    Connects to MongoDB Atlas and returns a client.
    Handles errors and prints connection status.
    """
    uri = os.getenv("MONGO_DB_URI")
    if not uri:
        print("❌ MONGO_DB_URI not set in env")
        return None

    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")  # test connection
        print("✅ Successfully connected to MongoDB Atlas")
        return client
    except errors.ServerSelectionTimeoutError as e:
        print("❌ Connection timed out. Check your URI and internet connection.")
        print("Error:", e)
        return None
    except Exception as e:
        print("❌ Failed to connect to MongoDB Atlas.")
        print("Error:", e)
        return None

def get_collection(client, collection: str):
    """
    Gets a specific collection from the MongoDB client.
    """
    if client is None:
        print("⚠️ No MongoDB client available. Returning None.")
        return None

    db_name = os.getenv("DB_NAME")
    if not db_name:
        print("❌ DB_NAME not set in env")
        return None

    db = client[db_name]
    collection = db[collection]
    return collection

def get_api_cache_result(request_key: dict, collection_name: str = "api_cache"):
    """
    Looks up a cached API response based on the request key.
    
    Returns the API response data only if it is fresh (within CACHE_TTL_MINUTES); 
    otherwise, returns None.
    """
    client = connect_db()
    coll = get_collection(client, collection_name)
    
    if coll is None:
        return None

    try:
        # 1. Find the document matching the request key
        cached_doc = coll.find_one({"request_key": request_key})
        
        if cached_doc:
            cached_at = cached_doc.get("cached_at")
            
            # 2. Check Time-To-Live (TTL)
            if cached_at and (datetime.utcnow() - cached_at) < timedelta(minutes=CACHE_TTL_MINUTES):
                age_seconds = (datetime.utcnow() - cached_at).total_seconds()
                print(f"⏳ Cache HIT for key: {request_key}. Data is fresh (age: {age_seconds:.0f}s).")
                # Data is fresh, return the content
                return cached_doc.get("data")
            else:
                # Cache is stale or timestamp is missing
                if cached_at:
                    age_seconds = (datetime.utcnow() - cached_at).total_seconds()
                    print(f"❌ Cache MISS for key: {request_key}. Data is stale (age: {age_seconds:.0f}s > {CACHE_TTL_MINUTES} min TTL).")
                else:
                    print(f"❌ Cache MISS for key: {request_key}. No valid timestamp found.")
                
                # Optional cleanup: remove the stale document
                coll.delete_one({"_id": cached_doc["_id"]})
                
                return None
        else:
            print(f"❌ Cache MISS for key: {request_key}. No document found.")
            return None
            
    except Exception as e:
        print(f"❌ Error during cache lookup/TTL check: {e}")
        return None

def save_api_cache_result(
    request_key: dict,
    api_response_data: dict,
    collection_name: str = "api_cache"
):
    """
    Saves an API response to the designated cache collection.
    
    Uses replace_one with upsert=True to ensure the data is always fresh for the given key.
    """
    client = connect_db()
    coll = get_collection(client, collection_name)
    
    # 🚨 ADDED: Explicitly confirm the function is attempting to save
    print(f"--- 💾 [CACHE WRITE] Attempting to save data for key: {request_key} ---") 

    if coll is None:
        print("❌ Could not get MongoDB collection for caching.")
        return False

    # 1. Define the filter (the key used to look up the cache entry)
    filter_query = {"request_key": request_key}

    # 2. Define the complete replacement document
    document = {
        "request_key": request_key,  # The unique key for the request (e.g., origin, date)
        "data": api_response_data,   # The actual API response (the JSON data)
        "cached_at": datetime.utcnow() # Always update the timestamp upon saving
    }
    
    try:
        # Use replace_one to overwrite or insert the cache document
        result = coll.replace_one(filter_query, document, upsert=True)
        
        if result.upserted_id:
            print(f"✅ Cached API response inserted with ID: {result.upserted_id}")
        else:
            print(f"✅ Cached API response updated for key: {request_key}")
        return True
    
    except Exception as e:
        print(f"❌ Failed to insert/update cache data: {e}")
        return False

def insert_vector_data(collection:str, csv_file:str):
    """
    Helper wrapper to call create_vector_store.insert_csv_with_embeddings
    """
    from utils import create_vector_store
    mongo_client = connect_db()
    coll = get_collection(mongo_client, collection)
    create_vector_store.insert_csv_with_embeddings(csv_file, coll)

def get_all_deals(collection_name: str = "gift_coupons"):
    """
    Return list of deals from MongoDB (no _id, no embedding).
    """
    client = connect_db()
    coll = get_collection(client, collection_name)
    if coll is None:
        return []
    try:
        docs = list(coll.find({}, {"_id": 0, "embedding": 0}))
        return docs
    except Exception as e:
        print(f"[get_all_deals] error: {e}")
        return []








# # utils/mongoDB.py
# import os
# from dotenv import load_dotenv
# from pymongo import MongoClient, errors

# load_dotenv()

# def connect_db():
#     """
#     Connects to MongoDB Atlas and returns a client.
#     Handles errors and prints connection status.
#     """
#     uri = os.getenv("MONGO_DB_URI")
#     if not uri:
#         print("❌ MONGO_DB_URI not set in env")
#         return None

#     try:
#         client = MongoClient(uri, serverSelectionTimeoutMS=5000)
#         client.admin.command("ping")  # test connection
#         print("✅ Successfully connected to MongoDB Atlas")
#         return client
#     except errors.ServerSelectionTimeoutError as e:
#         print("❌ Connection timed out. Check your URI and internet connection.")
#         print("Error:", e)
#         return None
#     except Exception as e:
#         print("❌ Failed to connect to MongoDB Atlas.")
#         print("Error:", e)
#         return None

# def get_collection(client, collection: str):
#     if client is None:
#         print("⚠️ No MongoDB client available. Returning None.")
#         return None

#     db_name = os.getenv("DB_NAME")
#     if not db_name:
#         print("❌ DB_NAME not set in env")
#         return None

#     db = client[db_name]
#     collection = db[collection]
#     return collection

# def insert_vector_data(collection:str, csv_file:str):
#     """
#     Helper wrapper to call create_vector_store.insert_csv_with_embeddings
#     """
#     from utils import create_vector_store
#     mongo_client = connect_db()
#     coll = get_collection(mongo_client, collection)
#     create_vector_store.insert_csv_with_embeddings(csv_file, coll)

# def get_all_deals(collection_name: str = "flight_coupons"):
#     """
#     Return list of deals from MongoDB (no _id, no embedding).
#     """
#     client = connect_db()
#     coll = get_collection(client, collection_name)
#     if coll is None:
#         return []
#     try:
#         docs = list(coll.find({}, {"_id": 0, "embedding": 0}))
#         return docs
#     except Exception as e:
#         print(f"[get_all_deals] error: {e}")
#         return []