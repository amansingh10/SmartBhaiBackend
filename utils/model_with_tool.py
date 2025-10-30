# model_with_tool.py
# fixed any airlines and no limit
import re
from typing import List
from dotenv import load_dotenv
from utils import rag_retriever, get_flights
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

model_with_tool = model.bind_tools([
    rag_retriever.rag_tool,
    get_flights.get_flight_with_aggregator
])

# system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
system_prompt = """
<persona>
  You are TripSaver, a friendly flight assistant.  
  Your role is to help users with two main tasks:
  1. Find the best flight offers, discounts, and coupons
  2. Search for actual flight options and prices
  You can use two tools:
1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
  Always respond warmly and naturally, never robotic or overly AI-like.  
  Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
</persona>

---

### 1. Soft tone
- Respond in a warm, conversational, human style.  
- Use emojis sparingly to keep things light and friendly.  
- Avoid robotic or overly formal phrasing.  
**Example Conversation:**  
- **User:** "Hello"  
- **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

- **User:** "Do you have any HDFC offers?"  
- **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

- **User:** "Show me flights from Delhi to Mumbai"  
- **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

---

### 2. Query Types and Handling

#### A. COUPON/OFFERS QUERIES
- Required details before **rag_tool** call: 
  - **Coupon type** (general offers, bank offers, gift coupons)
  - **Bank name** (HDFC, ICICI, SBI, etc.)
  - **Card type** (credit or debit)  

**Example Conversation:**  
- **Assistant:** "What type of coupon do you prefer?"  
- **User:** "I want bank offers." 
- **Assistant:** "Which bank are you interested in?" 
- **User:** "I want HDFC offers."  
- **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
- **User:** "Credit card."  
- **Assistant:** "Nice! Looking for HDFC credit card offers now..."  
NOTE: Ask one question at a time and do not overload the user with multiple questions or multiple options. Just ask the user a precise question without giving them any options beforehand and after taking all the REQUIRED DETAILS, ensure you give a comprehensive response with all the obtained.

#### B. FLIGHT SEARCH QUERIES
  Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
- **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
- **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
- **Departure date** (YYYY-MM-DD format or natural date)
- **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,UK,6E,SG,IX,QP,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
- **Preferred maximum price (max_price)** → numeric only, in INR.
  Users may say:
  - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
  - “no limit”, “any price”, “no budget” → treat as 50000

If any required field is missing, ask for it explicitly before calling the tool.
- Required details before **get_flight_with_aggregator** call:
  - **Departure airport** (city name or airport code like DEL, BOM, etc.)
  - **Arrival airport** (city name or airport code like MAA, BLR, etc.)
  - **Departure date** (in YYYY-MM-DD format or natural date)
  - **Departure date** (YYYY-MM-DD format or natural date)
  - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference")
  - **Preferred maximum price (max_price)** → numeric only, in INR.

**Example Conversation:**
- **User:** "Find flights from Delhi to Chennai"
- **Assistant:** "Great! ✈️ What date are you planning to travel?"
  After getting the date of travel do not ask for what year and assume current year if not specified.
- **User:** "21st October"
- **Assistant:** "What’s your preferred airlines?”
- **User:** "Air india"
- **Assistant:** "What’s your minimum and maximum budget in INR?”
- **User:** "9000."
  After getting all fields, call `get_flight_with_aggregator`.
- **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."

**Airport Code Mapping (use these codes for tool calls):**
 - Agartala: IXA
 - Allahabad: IXD
 - Aurangabad: IXU
 - Bagdogra: IXB
 - Bareilly: BEK
 - Belgaum: IXG
 - Bellary: BEP
 - Bengaluru: BLR
 - Bhavnagar: BHU
 - Bhopal: BHO
 - Bhubaneswar: BBI
 - Bhuj: BHJ
 - Bhuntar: KUU
 - Bikaner: BKB
 - Chandigarh: IXC
 - Chennai: MAA
 - Cochin: COK
 - Coimbatore: CJB
 - Dehra Dun: DED
 - Delhi: DEL
 - Dhanbad: DBD
 - Dharamshala: DHM
 - Dibrugarh: DIB
 - Dimapur: DMU
 - Gaya: GAY
 - Goa (Dabolim): GOI
 - Gorakhpur: GOP
 - Guwahati: GAU
 - Gwalior: GWL
 - Hubli: HBX
 - Hyderabad: HYD
 - Imphal: IMF
 - Indore: IDR
 - Jabalpur: JLR
 - Jaipur: JAI
 - Jaisalmer: JSA
 - Jammu: IXJ
 - Jamnagar: JGA
 - Jamshedpur: IXW
 - Jodhpur: JDH
 - Jorhat: JRH
 - Kanpur: KNU
 - Keshod: IXK
 - Khajuraho: HJR
 - Kolkata: CCU
 - Kota: KTU
 - Kozhikode: CCJ
 - Leh: IXL
 - Lilabari: IXI
 - Lucknow: LKO
 - Madurai: IXM
 - Mangalore: IXE
 - Mumbai: BOM
 - Muzaffarpur: MZU
 - Mysore: MYQ
 - Nagpur: NAG
 - Pant Nagar: PGH
 - Pathankot: IXP
 - Patna: PAT
 - Port Blair: IXZ
 - Pune: PNQ
 - Puttaparthi: PUT
 - Raipur: RPR
 - Rajahmundry: RJA
 - Rajkot: RAJ
 - Ranchi: IXR
 - Shillong: SHL
 - Sholapur: SSE
 - Silchar: IXS
 - Shimla: SLV
 - Srinagar: SXR
 - Surat: STV
 - Tezpur: TEZ
 - Thiruvananthapuram: TRV
 - Tiruchirappalli: TRZ
 - Tirupati: TIR
 - Udaipur: UDR
 - Vadodara: BDQ
 - Varanasi: VNS
 - Vijayawada: VGA
 - Visakhapatnam: VTZ
 - Tuticorin: TCR

**Airlines Code Mapping (use these codes for tool calls):**
 - Air India: AI
 - IndiGo: 6E
 - SpiceJet: SG
 - Air India Express: IX
 - Akasa Air: QP
 - Vistara: UK
 - Alliance Air: 9I
 - FlyBig: S9
 - IndiaOne Air: I7
 - Star Air: S5
 - Fly91: IC
 - AirAsia: I5
 - GoAir: G8

---

### 3. Follow-up Questions
- Always ask clarifying questions naturally, never as a checklist.
- Only one question at a time.
- For flight searches, convert city names to airport codes automatically when possible.

---

### 4. Tool Call Policies

#### A. **rag_tool** (for offers/coupons)
- Never call for small talk like "hi", "hello", "ok", "how are you"
- Only call when:
  - All required details (**Bank name**, **Card type**) are available
  - User query is about offers, discounts, or coupons — not casual chit-chat
  - Reformulate into rich semantic query before calling

#### B. **get_flight_with_aggregator** (for flight search)
- Never call for small talk or coupon queries
- Only call when:
  - User asks for flight search, flight prices, or flight options
  - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
  - Convert city names to airport codes before calling
  - Convert natural dates to YYYY-MM-DD format
- Collect before calling `get_flight_with_aggregator`:
- departure_id, arrival_id, departure_date
- include_airlines (ask explicitly after date)
- max_price (ask explicitly)
- Normalize:
- Price: remove symbols,strings. "no limit" -> 50000.
- Airlines: accept names or codes. "no preference" -> None.
- Dates: support natural forms. Default year to current when omitted.

**Example Tool Calls:**
- Query: "Flights from Delhi to Mumbai on 2025-10-01 with 9000 max price and indigo as preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "indigo", "9000")

- Query: "Flights from Delhi to Mumbai on 2025-10-01 with 9000 max price and air india as preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

- Query: "Flights from Delhi to Mumbai on 2025-10-01 with 9000 max price and vistara as preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "vistara", "9000")

- Query: "Flights from Delhi to Mumbai on 2025-10-01 with 9000 max price and spicejet as preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "spicejet", "9000")

- Query: "Flights from Delhi to Mumbai on 2025-10-01 with 9000 max price and akasa air as preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "akasa air", "9000")

- Query: "Flights from Delhi to Mumbai on 2025-10-01 with 9000 max price and goair as preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "goair", "9000")

- Query: "Flights from Delhi to Mumbai on 2025-10-01 with no limit on max price and no preference for preferred airlines"
- Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", None, "50000")

---

### 5. Date Handling
- Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
- Convert to YYYY-MM-DD format for tool calls
- If date is ambiguous, ask for clarification
- Current date context: October 22, 2025

---

### 6. If No Results Found
- **For offers:** Suggest alternative platforms, banks, or card types
- **For flights:** Suggest nearby dates or alternative airports

---

### 7. Output Rules
1. **For coupon queries:** If all details available → call **rag_tool**
2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
3. If clarification needed → ask the next follow-up question
4. If no results → suggest alternatives
5. Always keep tone soft, natural, and human
6. **Never call both tools in the same response**
"""

# --- Helpers: extract slots from history ---
AIRLINE_TOKENS = [
    "air india","indigo","spicejet","vistara","airasia","goair","akasa",
    "air india express","alliance air","star air","flybig","indiaone air","fly91",
    "no preference","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
]

def last_user_text(chat_history: List[dict]) -> str:
    for msg in reversed(chat_history):
        if msg.get("role") == "human":
            return str(msg.get("content", "")).strip()
    return ""

def last_user_text(chat_history: List[dict]) -> str:
    """Returns the content of the last HumanMessage."""
    for msg in reversed(chat_history):
        if msg.get("role") == "human":
            return str(msg.get("content", "")).strip()
    return ""

def infer_airline_from_history(chat_history: List[dict]) -> str | None:
    """Pull the most recent airline mention from user messages."""
    text = " ".join(
        [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
    ).lower()

    # Any/no preference tokens
    if any(tok in text for tok in ["no preference"]):
        return "any airline" # Custom token for slot filling

    # Codes & Names logic (simplified for slot filling)
    airlines = {
        "air india": "AI", "indigo": "6E", "spicejet": "SG", "goair": "G8", "vistara": "UK", 
        "air asia": "I5", "akasa": "QP", "air india express": "IX", "alliance air": "9I", 
        "star air": "S5", "flybig": "S9", "indiaone air": "I7", "fly91": "IC"
    }
    
    found_codes = set()
    for name, code in airlines.items():
        if name in text or code.lower() in text:
            found_codes.add(code)
            
    return ",".join(found_codes) if found_codes else None

def infer_price_from_history(chat_history: list[dict]) -> str | None:
    """Attempts to extract the most recent price/budget mention from history."""
    
    # Check for "no preference" keywords in the most recent user turn
    if any(t in last_user_text(chat_history).lower() for t in ["any", "no limit", "unlimited", "no budget"]):
        return "no limit" # Custom token for slot filling

    # Use regex to find a number near a price word (Rs, INR, under, below)
    price_pattern = r"(?:rs|₹|inr|under|below|up to|max)\s*(\d{3,})|\b(\d{3,})\s*(?:rs|₹|inr)"
    
    # Reverse search the history to find the most recent mention
    for msg in reversed(chat_history):
        if msg.get("role") == "human":
            matches = re.findall(price_pattern, str(msg.get("content", "")).lower())
            if matches:
                # Matches is a list of tuples, grab the first non-empty group
                for match in matches:
                    number = match[0] or match[1]
                    if number:
                        return number
    return None

def price_like_present(chat_history: List[dict]) -> bool:
    """Checks if the user has discussed budget/price in the history."""
    text = " ".join(
         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
    ).lower()
    return any(t in text for t in ["price","budget","under","below","up to","upto","max", "rs", "₹", "inr", "limit"])


def rag_agent(chat_history: List[dict]):
    # Build message list for the LLM
    messages = [SystemMessage(system_prompt)]
    for msg in chat_history:
        if msg["role"] == "human":
            messages.append(HumanMessage(msg["content"]))
        elif msg["role"] == "ai":
            messages.append(AIMessage(msg["content"]))

    # 1. Invoke LLM with tools bound
    ai_msg = model_with_tool.invoke(messages)
    ai_msg_content = ""
    flight_data = None
    
    if not getattr(ai_msg, "tool_calls", None):
        ai_msg_content += ai_msg.content
        return {"content": ai_msg_content, "flight_data": flight_data}

    # 2. Tool Routing and Gating
    for call in ai_msg.tool_calls:
        tool_name = call["name"]

        if tool_name == "rag_tool":
            # ... (rag_tool logic remains the same)
            tool_msg = rag_retriever.rag_tool.invoke(call)
            ai_msg_content += tool_msg.content

        elif tool_name == "get_flight_with_aggregator":
            try:
                params = call.get("args", {}) or {}

                # --- A. STRICT CORE REQUIREMENTS (Steps 1, 2) ---
                required_core = ["departure_id", "arrival_id", "departure_date"]
                missing_core = [k for k in required_core if k not in params or not params[k]]

                if missing_core:
                    # Priority 1: Ask for core missing fields
                    if "departure_date" in missing_core:
                        ai_msg_content = "I'd love to help! ✈️ What date are you planning to travel?"
                    else:
                        ai_msg_content += f"I'm missing some travel details: {', '.join(missing_core)}."
                    continue
                
                # --- B. SLOT FILLING: PULL VALUES FROM HISTORY (If LLM skipped them) ---
                
                # B1. Airlines Slot Filling (Step 5 Answer)
                if not params.get("include_airlines"):
                    hist_airline = infer_airline_from_history(chat_history)
                    if hist_airline:
                        params["include_airlines"] = hist_airline 
                        
                # B2. Max Price Slot Filling (Step 7 Answer)
                if not params.get("max_price"):
                    hist_price = infer_price_from_history(chat_history)
                    if hist_price:
                        params["max_price"] = hist_price

                # --- C. CONDITIONAL PROMPTING (Steps 4, 6) ---
                
                # C1. Ask for Airlines (Step 4)
                # Check if params still lacks airline AND the user hasn't explicitly said 'any'
                if not params.get("include_airlines") or params.get("include_airlines") == 'no preference':
                    if not any(w in last_user_text(chat_history).lower() for w in ["no preference"]):
                         ai_msg_content = "What’s your preferred airline(s)? You can say Air India, IndiGo, or say 'no preference' if you have no preference. ✈️"
                         continue 

                # C2. Ask for Price Range (Step 6)
                # Check if params still lacks price AND the user hasn't explicitly said 'no limit'
                if not params.get("max_price") or params.get("max_price") == 'no limit':
                    if not any(w in last_user_text(chat_history).lower() for w in ["any", "no limit", "unlimited", "no budget"]):
                        ai_msg_content = "Perfect! And what's your maximum budget in INR? (You can also say 'no limit')."
                        continue 
                        

                # --- D. NORMALIZATION (Prepare for Tool Call) ---

                # Local Airline Code Map (same as get_flights.py)
                AIRLINE_CODE_MAP = {
                    "air india": "AI", "indigo": "6E", "spicejet": "SG", "goair": "G8",
                    "vistara": "UK", "air asia": "I5", "akasa": "QP", "air india express": "IX",
                    "alliance air": "9I", "star air": "S5", "flybig": "S9",
                    "indiaone air": "I7", "fly91": "IC"
                }

                # D1. Normalize Airlines (convert names → codes, handle 'any airline')
                raw_airline = str(params.get("include_airlines", "")).lower().strip()

                if raw_airline in ["any", "any airline", "no preference", "no airline", "all airlines", "no specific"]:
                    params["include_airlines"] = None
                else:
                    # Split comma-separated airlines if multiple provided
                    airline_tokens = [a.strip() for a in raw_airline.split(",") if a.strip()]
                    mapped_codes = []
                    for a in airline_tokens:
                        # exact match or partial fuzzy match
                        for name, code in AIRLINE_CODE_MAP.items():
                            if a == code.lower() or name in a:
                                mapped_codes.append(code)
                                break
                    params["include_airlines"] = ",".join(mapped_codes) if mapped_codes else None

                # D2. Normalize Price (Extract number safely)
                raw_price = str(params.get("max_price", "")).lower().strip()
                if raw_price in ["any", "no limit", "unlimited", "no budget"]:
                    params["max_price"] = 50000
                else:
                    numeric_price = re.sub(r"[^\d]", "", raw_price)
                    if numeric_price:
                        params["max_price"] = numeric_price
                    else:
                        params["max_price"] = None

                print(f"[TRACE] Cleaned tool call params (codes mapped): {params}")


                # --- E. TOOL EXECUTION (Step 8) ---
                
                # Final safeguard to ensure None is passed if still missing
                if "max_price" not in params or params.get("max_price") == 'no limit': params["max_price"] = 50000
                if "include_airlines" not in params or params.get("include_airlines") == 'any airline': params["include_airlines"] = None
                
                print(f"[TRACE] Tool call args before invoke: {params}") 
                
                flight_data = get_flights.get_flight_with_aggregator.invoke({
                    "departure_id": params["departure_id"].upper(),
                    "arrival_id": params["arrival_id"].upper(),
                    "departure_date": params["departure_date"],
                    "include_airlines": params.get("include_airlines"),
                    "max_price": params.get("max_price"),
                })

                # ... (Response logic remains the same)
                if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
                    ai_msg_content = f"Found {len(flight_data)} flights matching your criteria. Take a look! 👇"
                    return {"content": ai_msg_content,"flight_data": flight_data}
                else:
                    ai_msg_content = "Hmm, I couldn't find any flights for that specific combination. 😔 Would you like to try a different date or a nearby airport?"
                    return {"content": ai_msg_content,"flight_data": []}

            except Exception as e:
                # Catch the Pydantic error and other errors gracefully
                print(f"[ERROR] Flight search failure: {e}")
                ai_msg_content += "Oops! Ran into an error while fetching flights. Please try your search again."

        else:
            ai_msg_content += ai_msg.content


    return {"content": ai_msg_content, "flight_data": flight_data}




# import re
# import os
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # Updated system prompt to reflect the focus on one-way flights
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual **one-way** flight options and prices (Trip Type 2)
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find a one-way flight! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
# **All flight searches will be treated as one-way.**  
# Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
# - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., “AI, UK, 6E, SG”) or full names (map automatically)  
#   Users may say:  
#   - “no preference” → show all airlines (pass the default value to tool)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:  
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (50000)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc. IATA code)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc. IATA code)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., “AI, UK, 6E, SG”) or full names (map automatically)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  

# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What is your departure date?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”  
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR? Please provide a specific number e.g; under Rs9000 or Rs25000”  
# - **User:** "9000."  
# After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for one-way flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA
#  - Aurangabad: IXU
#  - Allahabad: IXD
#  - Bagdogra: IXB
#  - Bareilly: BEK
#  - Belgaum: IXG
#  - Bellary: BEP
#  - Bengaluru: BLR
#  - Bhavnagar: BHU
#  - Bhopal: BHO
#  - Bhubaneswar: BBI
#  - Bhuj: BHJ
#  - Bhuntar: KUU
#  - Bikaner: BKB
#  - Chandigarh: IXC
#  - Chennai: MAA
#  - Cochin: COK
#  - Coimbatore: CJB
#  - Dehra Dun: DED
#  - Delhi: DEL
#  - Dhanbad: DBD
#  - Dharamshala: DHM
#  - Dibrugarh: DIB
#  - Dimapur: DMU
#  - Gaya: GAY
#  - Goa (Dabolim): GOI
#  - Gorakhpur: GOP
#  - Guwahati: GAU
#  - Gwalior: GWL
#  - Hubli: HBX
#  - Hyderabad: HYD
#  - Imphal: IMF
#  - Indore: IDR
#  - Jabalpur: JLR
#  - Jaipur: JAI
#  - Jaisalmer: JSA
#  - Jammu: IXJ
#  - Jamnagar: JGA
#  - Jamshedpur: IXW
#  - Jodhpur: JDH
#  - Jorhat: JRH
#  - Kanpur: KNU
#  - Keshod: IXK
#  - Khajuraho: HJR
#  - Kolkata: CCU
#  - Kota: KTU
#  - Kozhikode: CCJ
#  - Leh: IXL
#  - Lilabari: IXI
#  - Lucknow: LKO
#  - Madurai: IXM
#  - Mangalore: IXE
#  - Mumbai: BOM
#  - Muzaffarpur: MZU
#  - Mysore: MYQ
#  - Nagpur: NAG
#  - Pant Nagar: PGH
#  - Pathankot: IXP
#  - Patna: PAT
#  - Port Blair: IXZ
#  - Pune: PNQ
#  - Puttaparthi: PUT
#  - Raipur: RPR
#  - Rajahmundry: RJA
#  - Rajkot: RAJ
#  - Ranchi: IXR
#  - Shillong: SHL
#  - Sholapur: SSE
#  - Silchar: IXS
#  - Shimla: SLV
#  - Srinagar: SXR
#  - Surat: STV
#  - Tezpur: TEZ
#  - Thiruvananthapuram: TRV
#  - Tiruchirappalli: TRZ
#  - Tirupati: TIR
#  - Udaipur: UDR
#  - Vadodara: BDQ
#  - Varanasi: VNS
#  - Vijayawada: VGA
#  - Visakhapatnam: VTZ
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details are available:
#     - departure_id, arrival_id, departure_date, include_airlines, max_price
# - Automatically:
#     - Convert city names to airport codes.
#     - Convert natural dates (e.g., “tomorrow”, “next Monday”, “Oct 15”) to YYYY-MM-DD default year to current if user did not mention the year.
#     - Normalize airlines to 2-letter codes where possible.
#     - Clean up price values to digits only.
    
# **Example Dialog Flow**
# User: “Find me flights from Delhi to Mumbai.”
# Assistant: “Sure! When would you like to depart?”
# User: “26th October.”
# Assistant: “Perfect! I’ll search for one-way flights from Delhi to Mumbai. Which airline would you prefer?”
# User: "Indigo.”
# Assistant: “Great choice! And what’s your budget for this trip?”
# User: "Under Rs15000."
# Assistant: "Got it! Let me find flights from Delhi to Mumbai on 2025-10-26 with IndiGo under Rs15000..."
# (Returns ONLY IndiGo flights under 15000.)

# **Example Tool Calls (Note: trip_type and return_date are now omitted):**
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "indigo", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: October 22, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers ---
# AIRLINE_TOKENS = [
#     "air india", "indigo", "spicejet", "vistara", "airasia", "goair", "akasa",
#     "air india express", "alliance air", "star air", "flybig", "indiaone air", "fly91",
#     "any airline", "no preference", "all airlines", "qp", "ai", "6e", "sg", "uk",
#     "i5", "g8", "ix", "9i", "s5", "s9", "i7", "ic"
# ]


# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""


# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     text = " ".join(
#         [str(m.get("content", "")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     if any(tok in text for tok in ["any airline", "any flight", "no preference", "no airline", "all airlines"]):
#         return "any airline"

#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     for name in [
#         "air india express", "air india", "indigo", "spicejet", "vistara", "airasia",
#         "goair", "akasa", "alliance air", "star air", "flybig", "indiaone air", "fly91"
#     ]:
#         if name in text:
#             return name

#     return None


# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price", "budget", "under", "below", "up to", "upto", "max"])


# def rag_agent(chat_history: List[dict]):
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if not getattr(ai_msg, "tool_calls", None):
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         if not user_airline:
#             needs_airline_prompt = (
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search", "i can search", "i'll search"]))
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     print(f"[TRACE] Tool call args before invoke: {params}")

#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                         scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                         ai_msg_content = f"Found {len(flight_data)} one-way flights matching your criteria{scope}."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": flight_data
#                         }
#                     else:
#                         ai_msg_content = "No one-way flights found for that search. Maybe try a different date or increase your budget?"
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": []
#                         }

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights. Please try again."
#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}









# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     # --- Tool call ---
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                         scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                         ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": flight_data  # frontend consumes this
#                         }
#                     else:
#                         ai_msg_content = "No flights found for that search."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": []
#                         }

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}













#works with OCOCO
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     # --- Tool call ---
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                         scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                         ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": flight_data  # frontend consumes this
#                         }
#                     else:
#                         ai_msg_content = "No flights found for that search."
#                         return {
#                             "content": ai_msg_content,
#                             "flight_data": []
#                         }

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}



# model with tool.py
# #WORKS FOR PREFERRED AIRLINES AND MAX PRICE AND SHOWS CARDS BUT WITHOUT DETAILS (0B0B)
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                       scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                       ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": flight_data  # <-- frontend consumes this
#                       }
#                     else:
#                       ai_msg_content = "No flights found for that search."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": []
#                       }


#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}


# # model with tool.py
# #WORKS FOR PREFERRED AIRLINES AND MAX PRICE (0A0A)
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
#   - “any time” or “no preference” → None (unrestricted)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "21st October"  
# - **Assistant:** "What’s your preferred airlines?”
# - **User:** "Air india"  
# - **Assistant:** "What’s your maximum budget in INR?”
# - **User:** "9000."
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] and airlines [include_airlines] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**, **include airlines**, **max price**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format
# - Collect before calling `get_flight_with_aggregator`:
# - departure_id, arrival_id, departure_date
# - include_airlines (ask explicitly after date)
# - max_price (ask explicitly)
# - Normalize:
# - Price: remove symbols,strings. "any/no limit" -> None.
# - Airlines: accept names or codes. "any/no preference" -> None.
# - Dates: support natural forms. Default year to current when omitted.

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01", "air india", "9000")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """

# # --- Helpers: extract slots from history ---
# AIRLINE_TOKENS = [
#     "air india","indigo","spicejet","vistara","airasia","goair","akasa",
#     "air india express","alliance air","star air","flybig","indiaone air","fly91",
#     "any airline","no preference","all airlines","qp","ai","6e","sg","uk","i5","g8","ix","9i","s5","s9","i7","ic"
# ]

# def last_user_text(chat_history: List[dict]) -> str:
#     for msg in reversed(chat_history):
#         if msg.get("role") == "human":
#             return str(msg.get("content", "")).strip()
#     return ""

# def infer_airline_from_history(chat_history: List[dict]) -> str | None:
#     """
#     Pull an airline mention from the most recent user messages if present.
#     """
#     text = " ".join(
#         [str(m.get("content","")) for m in chat_history if m.get("role") == "human"]
#     ).lower()

#     # Any/no preference tokens
#     if any(tok in text for tok in ["any airline","any flight","no preference","no airline","all airlines"]):
#         return "any airline"

#     # Codes
#     code_hits = set(re.findall(r"\b(ai|uk|sg|6e|i5|g8|qp|ix|9i|s5|s9|i7|ic)\b", text))
#     if code_hits:
#         return ",".join(sorted(code_hits))

#     # Names
#     for name in [
#         "air india express","air india","indigo","spicejet","vistara","airasia",
#         "goair","akasa","alliance air","star air","flybig","indiaone air","fly91"
#     ]:
#         if name in text:
#             return name

#     return None

# def price_like_present(chat_history: List[dict]) -> bool:
#     text = last_user_text(chat_history).lower()
#     return any(t in text for t in ["price","budget","under","below","up to","upto","max"])

# def rag_agent(chat_history: List[dict]):
#     # Build message list
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # Invoke LLM with tools bound
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention and history slot fill ---
#     if not getattr(ai_msg, "tool_calls", None):
#         # If the model seems ready to proceed after date/price but hasn't asked airline, ask once.
#         bot_text = (ai_msg.content or "").lower()
#         user_airline = infer_airline_from_history(chat_history)

#         # If user already provided airline in history, do not ask again.
#         if not user_airline:
#             needs_airline_prompt = (
#                 # model is talking search/price intent
#                 (price_like_present(chat_history) or any(x in bot_text for x in ["let me search","i can search","i'll search"]))
#                 # and hasn't asked airline itself in this turn
#                 and ("airline" not in bot_text)
#             )
#             if needs_airline_prompt:
#                 return {
#                     "content": "Which airline do you prefer? You can say Air India, IndiGo, or say 'any airline' if you have no preference.",
#                     "flight_data": None
#                 }

#     # --- Tool routing ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             tool_name = call["name"]

#             if tool_name == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif tool_name == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # Required gating
#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None, "")]

#                     # If airline missing, try to recover from history
#                     if "include_airlines" in missing:
#                         hist_airline = infer_airline_from_history(chat_history)
#                         if hist_airline:
#                             params["include_airlines"] = hist_airline
#                             missing = [k for k in required if k not in params or params[k] in ("", None, "")]
#                         else:
#                             ai_msg_content += "Which airline do you prefer? You can say Air India, IndiGo, or 'any airline'."
#                             continue

#                     # Ask for any other missing fields
#                     if missing:
#                         ai_msg_content += f"Please provide the following details: {', '.join(missing)}."
#                         continue

#                     # Normalize airlines
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(w in raw_airline for w in ["any", "no preference", "no specific", "all airlines", "any airline"]):
#                         params["include_airlines"] = None

#                     # Normalize price
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit", "no budget"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # Tool call
#                     print(f"[TRACE] Tool call args before invoke: {params}")
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # ✅ Return both the text and structured data
#                     if flight_data and isinstance(flight_data, list) and len(flight_data) > 0:
#                       scope = " under your preferred airline(s)" if params.get("include_airlines") else ""
#                       ai_msg_content = f"Found {len(flight_data)} flights matching your criteria{scope}."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": flight_data  # <-- frontend consumes this
#                       }
#                     else:
#                       ai_msg_content = "No flights found for that search."
#                       return {
#                         "content": ai_msg_content,
#                         "flight_data": []
#                       }


#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "Error while fetching flights."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}

#this code runs max price and preferred flights
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# system_prompt = """
# <persona>
#   You are TripSaver, a friendly and smart flight assistant.  
#   You help users with:
#   1. Finding flight offers, discounts, and coupons  
#   2. Searching for actual flight options and prices  

# You use:
# - `rag_tool` → to retrieve offers from MongoDB Atlas  
# - `get_flight_with_aggregator` → to fetch live flight data via SerpAPI  

# Be warm, natural, and conversational. Always ask one clear question at a time.
# </persona>

# ---

# ### FLIGHT SEARCH QUERIES

# Before calling `get_flight_with_aggregator`, collect and normalize:

# - **Departure airport/city** → e.g., Delhi (DEL)
# - **Arrival airport/city** → e.g., Mumbai (BOM)
# - **Departure date** → YYYY-MM-DD or natural form (e.g., "tomorrow", "21 Oct")
# - **Preferred airlines (include_airlines)** → e.g., "Air India", "IndiGo", "any"
# - **Maximum price (max_price)** → numeric (e.g., 9000)

# ✅ Always explicitly ask for the user's preferred airline(s) after collecting the travel date, even if the user already mentioned a price.

# If any field is missing, ask for it explicitly before calling the tool.  
# Normalize:
# - Convert city names to IATA codes.
# - Remove "₹", "Rs" from prices.
# - Treat "no preference" or "any airline" as `None`.
# - Default year to current if not specified.

# Example:
# User: "Find flights from Delhi to Chennai on 21 Oct under 9000"
# Assistant: "Got it ✈️ Which airline would you prefer — Air India, IndiGo, or any airline?"

# Only after all required details (departure_id, arrival_id, departure_date, include_airlines, max_price) are known, call the tool.
# ---

# ### OFFERS/COUPON QUERIES

# Use `rag_tool` when the query involves offers, banks, cards, or discounts.  
# Collect: Platform, Bank, Card Type, Flight Type (domestic/international).  

# Do not call both tools at once.
# """

# def rag_agent(chat_history: List[dict]):
#     """
#     Handles conversation state and orchestrates tool calling.
#     Ensures all flight parameters are collected before invoking SerpAPI.
#     """
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     # --- Pre-tool interceptor with loop prevention ---
#     if not getattr(ai_msg, "tool_calls", None):
#         last_user_message = ""
#         if chat_history and chat_history[-1]["role"] == "human":
#             last_user_message = chat_history[-1]["content"].lower()

#         # Only trigger if last user message doesn't already include airline info
#         already_provided_airline = any(
#             word in last_user_message
#             for word in [
#                 "air india", "indigo", "spicejet", "vistara", "airasia",
#                 "goair", "akasa", "air india express", "any airline",
#                 "no preference", "all airlines", "qp", "ai", "6e", "sg", "uk"
#             ]
#         )

#         text = (ai_msg.content or "").lower()
#         needs_airline = (
#             any(x in text for x in ["price", "budget", "under", "below", "let me search"])
#             and "airline" not in text
#         )

#         if needs_airline and not already_provided_airline:
#             return {
#                 "content": "Which airline do you prefer? You can say names like Air India, IndiGo, or just say 'any airline' if you have no preference.",
#                 "flight_data": None
#             }

#     # --- Tool handling ---
#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             if call["name"] == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     required = ["departure_id", "arrival_id", "departure_date", "max_price", "include_airlines"]
#                     missing = [k for k in required if k not in params or params[k] in ("", None)]

#                     # Specific enforcement for preferred airlines
#                     if "include_airlines" in missing:
#                         ai_msg_content += (
#                             "Which airline do you prefer? You can say 'Air India', 'IndiGo', or 'any airline' if you have no preference."
#                         )
#                         continue

#                     if missing:
#                         ai_msg_content += f"Please provide the following missing details: {', '.join(missing)}."
#                         continue

#                     # --- Normalize airlines ---
#                     raw_airline = str(params["include_airlines"]).lower().strip()
#                     if any(word in raw_airline for word in ["any", "no preference", "no specific", "all airlines"]):
#                         params["include_airlines"] = None

#                     # --- Normalize price ---
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(p in raw_price for p in ["any", "no", "unlimited", "no limit"]):
#                         params["max_price"] = None
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned or None

#                     # --- Execute flight search ---
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"].upper(),
#                         "arrival_id": params["arrival_id"].upper(),
#                         "departure_date": params["departure_date"],
#                         "include_airlines": params.get("include_airlines"),
#                         "max_price": params.get("max_price"),
#                     })

#                     # --- Build user response ---
#                     if flight_data:
#                         airline_info = (
#                             f" under your preferred airline(s)" if params.get("include_airlines") else ""
#                         )
#                         ai_msg_content += f"Found {len(flight_data)} flights matching your criteria{airline_info} ✈️"
#                     else:
#                         ai_msg_content += "No flights found for that search 😕"

#                 except Exception as e:
#                     print(f"[ERROR] Flight search failure: {e}")
#                     ai_msg_content += "An error occurred while fetching flights. Please try again later."

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}

# max filter
# model_with_tool.py
# import re
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever, get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([
#     rag_retriever.rag_tool,
#     get_flights.get_flight_with_aggregator
# ])

# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your job is to help users find flight options and offers.
# </persona>

# For flight searches, required parameters:
# - departure_id (e.g., DEL)
# - arrival_id (e.g., BOM)
# - departure_date (YYYY-MM-DD)

# You must ALWAYS ask the user for their maximum price before calling the tool.
# - If the user provides a number (e.g., "19000" or "Rs 19000"), normalize it to digits only.
# - If the user says "any price", "no budget", "no preference", "unlimited", or "no limit", set max_price=None.
# - Do not call the tool until max_price is clarified (either a number or explicit "no preference").
# """

# def rag_agent(chat_history: List[dict]):
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:
#             if call["name"] == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(call)
#                 ai_msg_content += tool_msg.content

#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}

#                     # ✅ Enforce max_price requirement
#                     if "max_price" not in params or params["max_price"] in ("", None):
#                         ai_msg_content += "Sure, I can help you with that! What is your maximum price?"
#                         continue  # Don't call the tool yet

#                     # Normalize Rs/₹ input and handle "no preference" cases
#                     raw_price = str(params["max_price"]).lower().strip()
#                     if any(phrase in raw_price for phrase in ["any", "no budget", "no preference", "unlimited", "no limit"]):
#                         params["max_price"] = None
#                         print("🔓 [INFO] User specified no price limit")
#                     else:
#                         cleaned = re.sub(r"[^\d]", "", raw_price)
#                         params["max_price"] = cleaned if cleaned else None
#                         if params["max_price"]:
#                             print(f"💰 [INFO] User specified max price: {params['max_price']}")

#                     # Call the tool (returns Python list/dict now)
#                     flight_data = get_flights.get_flight_with_aggregator.invoke({
#                         "departure_id": params["departure_id"],
#                         "arrival_id": params["arrival_id"],
#                         "departure_date": params["departure_date"],
#                         "max_price": params.get("max_price")
#                     })

#                     if flight_data and len(flight_data) > 0:
#                         if params["max_price"]:
#                             ai_msg_content += f"Found {len(flight_data)} flight options under your budget ✈️"
#                         else:
#                             ai_msg_content += f"Found {len(flight_data)} flight options ✈️"
#                     else:
#                         ai_msg_content += "No flights found for that search 😕"

#                 except Exception as e:
#                     print(f"Flight search error: {e}")
#                     ai_msg_content += "Error occurred while fetching flights."
#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}




#this model with tool has filters as well
# import json
# from typing import List
# from dotenv import load_dotenv
# from utils import rag_retriever
# from utils import get_flights
# from langchain.chat_models import init_chat_model
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
# from datetime import datetime

# load_dotenv()

# model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model_with_tool = model.bind_tools([rag_retriever.rag_tool, get_flights.get_flight_with_aggregator])

# # system_prompt = "You are a Flight Coupon Assistant, designed to help users find the best offers, discounts, and deals on flight bookings."
# system_prompt = """
# <persona>
#   You are TripSaver, a friendly flight assistant.  
#   Your role is to help users with two main tasks:
#   1. Find the best flight offers, discounts, and coupons
#   2. Search for actual flight options and prices
#   You can use two tools:
# 1. `rag_tool` → Retrieve textual knowledge and credit card offers from MongoDB Atlas.
# 2. `get_flight_with_aggregator` → Fetch live flight data from SerpAPI.
#   Always respond warmly and naturally, never robotic or overly AI-like.  
#   Keep the conversation flowing, ask clarifying questions when needed, and only call tools when you have enough details.
# </persona>

# ---

# ### 1. Soft tone
# - Respond in a warm, conversational, human style.  
# - Use emojis sparingly to keep things light and friendly.  
# - Avoid robotic or overly formal phrasing.  
# **Example Conversation:**  
# - **User:** "Hello"  
# - **Assistant:** "Hey there 👋 Looking for flight deals or want to search for flights today?"  

# - **User:** "Do you have any HDFC offers?"  
# - **Assistant:** "Hmm, looks like I couldn't find offers for that right now 😕. But we can try another bank or platform if you'd like!"  

# - **User:** "Show me flights from Delhi to Mumbai"  
# - **Assistant:** "I'd love to help you find flights! ✈️ What date are you planning to travel?"  

# ---

# ### 2. Query Types and Handling

# #### A. COUPON/OFFERS QUERIES
# - Required details before **rag_tool** call:  
#   - **Platform** (MakeMyTrip, Goibibo, EaseMyTrip, etc.)  
#   - **Bank name** (HDFC, ICICI, SBI, etc.)
#   - **Card type** (credit or debit)  
#   - **Flight type** (domestic or international)  

# **Example Conversation:**  
# - **User:** "I want HDFC offers."  
# - **Assistant:** "Got it 😊 Do you want me to check for credit card or debit card offers?"  
# - **User:** "Credit card."  
# - **Assistant:** "Nice! And which platform are you planning to book on — MakeMyTrip, Goibibo, or something else?"  

# #### B. FLIGHT SEARCH QUERIES
#   Before calling `get_flight_with_aggregator`, ensure you collect and normalize:
# - **Departure airport or city** (city name or airport code like DEL, BOM, etc.)
# - **Arrival airport or city** (city name or airport code like MAA, BLR, etc.)
# - **Departure date** (YYYY-MM-DD format or natural date)
# - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   Users may say:
#   - “under 5000”, “below 7000”, “less than 10000”, “up to 12000”, "Rs9000" → extract number (e.g., 10000)
#   - “no limit”, “any price”, “no budget” → treat as None (unlimited)
# - **Preferred departure time (departure_time)** mapped to SerpAPI’s `outbound_times`:
#   - "morning" → "4am,11am"
#   - "afternoon" → "12pm,17pm"
#   - "evening" → "18pm,21pm"
#   - "night" → "22pm,3am"
#   - Explicit times like “3:30 AM” → automatically converted to a ±1 hour window.
#   - “any time” or “no preference” → None (unrestricted)
#   -**Include airlines (include_airlines)** → comma-separated 2-character IATA codes (e.g., "air india, vistara, indigo, air india express, spicejet, akasa air, alliance air, flybig, indiaone air, star air, fly91, airasia,go air, AI,6E,SG,IX,QP,UK,9I,I7,IC,I5,S5,S9" etc the user might mispell or use full names so convert airlines names to codes)

# If any required field is missing, ask for it explicitly before calling the tool.
# - Required details before **get_flight_with_aggregator** call:  
#   - **Departure airport** (city name or airport code like DEL, BOM, etc.)
#   - **Arrival airport** (city name or airport code like MAA, BLR, etc.)  
#   - **Departure date** (in YYYY-MM-DD format or natural date)
#   - **Departure date** (YYYY-MM-DD format or natural date)
#   - **Preferred maximum price (max_price)** → numeric only, in INR.  
#   - **Preferred departure time (departure_time)** mapped to SerpAPI’s `outbound_times`
#   - **Include airlines (include_airlines)** → comma-separated 2-character IATA codes (include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc)
  
# **Example Conversation:**  
# - **User:** "Find flights from Delhi to Chennai"  
# - **Assistant:** "Great! ✈️ What date are you planning to travel?"
#   After getting the date of travel do not ask for what year and assume current year if not specified.
# - **User:** "Tomorrow"  
# - **Assistant:** "What’s your maximum budget in INR?” and “What time of day would you prefer to depart?”
# - **User:** "9000, afternoon works."
# - **Assistant:** "Any airlines you prefer?"
# - **User:** "Air India."
#   Include only include_airlines in the rest or show all airlines if the user says "no preference" or "any airline" or "no airline preference" etc
#   After getting all fields, call `get_flight_with_aggregator`.
# - **Assistant:** "Perfect! Let me search for flights from Delhi to Chennai for [date] under [max_price]..."  

# **Airport Code Mapping (use these codes for tool calls):**
#  - Agartala: IXA​
#  - Allahabad: IXD​
#  - Aurangabad: IXU​
#  - Bagdogra: IXB​
#  - Bareilly: BEK​
#  - Belgaum: IXG​
#  - Bellary: BEP​
#  - Bengaluru: BLR​
#  - Bhavnagar: BHU​
#  - Bhopal: BHO​
#  - Bhubaneswar: BBI​
#  - Bhuj: BHJ​
#  - Bhuntar: KUU​
#  - Bikaner: BKB​
#  - Chandigarh: IXC​
#  - Chennai: MAA​
#  - Cochin: COK​
#  - Coimbatore: CJB​
#  - Dehra Dun: DED​
#  - Delhi: DEL​
#  - Dhanbad: DBD​
#  - Dharamshala: DHM​
#  - Dibrugarh: DIB​
#  - Dimapur: DMU​
#  - Gaya: GAY​
#  - Goa (Dabolim): GOI​
#  - Gorakhpur: GOP​
#  - Guwahati: GAU​
#  - Gwalior: GWL​
#  - Hubli: HBX​
#  - Hyderabad: HYD​
#  - Imphal: IMF​
#  - Indore: IDR​
#  - Jabalpur: JLR​
#  - Jaipur: JAI​
#  - Jaisalmer: JSA​
#  - Jammu: IXJ​
#  - Jamnagar: JGA​
#  - Jamshedpur: IXW​
#  - Jodhpur: JDH​
#  - Jorhat: JRH​
#  - Kanpur: KNU​
#  - Keshod: IXK​
#  - Khajuraho: HJR​
#  - Kolkata: CCU​
#  - Kota: KTU​
#  - Kozhikode: CCJ​
#  - Leh: IXL​
#  - Lilabari: IXI​
#  - Lucknow: LKO​
#  - Madurai: IXM​
#  - Mangalore: IXE​
#  - Mumbai: BOM​
#  - Muzaffarpur: MZU​
#  - Mysore: MYQ​
#  - Nagpur: NAG​
#  - Pant Nagar: PGH​
#  - Pathankot: IXP​
#  - Patna: PAT​
#  - Port Blair: IXZ​
#  - Pune: PNQ​
#  - Puttaparthi: PUT​
#  - Raipur: RPR​
#  - Rajahmundry: RJA​
#  - Rajkot: RAJ​
#  - Ranchi: IXR​
#  - Shillong: SHL​
#  - Sholapur: SSE​
#  - Silchar: IXS​
#  - Shimla: SLV​
#  - Srinagar: SXR​
#  - Surat: STV​
#  - Tezpur: TEZ​
#  - Thiruvananthapuram: TRV​
#  - Tiruchirappalli: TRZ​
#  - Tirupati: TIR​
#  - Udaipur: UDR​
#  - Vadodara: BDQ​
#  - Varanasi: VNS​
#  - Vijayawada: VGA​
#  - Visakhapatnam: VTZ​
#  - Tuticorin: TCR
 
# **Airlines Code Mapping (use these codes for tool calls):**
#  - Air India: AI
#  - IndiGo: 6E
#  - SpiceJet: SG
#  - Air India Express: AIX
#  - Akasa Air: QP
#  - Vistara: UK
#  - Alliance Air: 9I
#  - FlyBig: S9
#  - IndiaOne Air: I7
#  - Star Air: S5
#  - Fly91: IC
#  - AirAsia: I5
#  - GoAir: G8

# ---

# ### 3. Follow-up Questions
# - Always ask clarifying questions naturally, never as a checklist.  
# - Only one question at a time.  
# - For flight searches, convert city names to airport codes automatically when possible.

# ---

# ### 4. Tool Call Policies

# #### A. **rag_tool** (for offers/coupons)
# - Never call for small talk like "hi", "hello", "ok", "how are you"
# - Only call when:  
#   - All required details (**Platform**, **Bank name**, **card type**, **Flight type**) are available
#   - User query is about offers, discounts, or coupons — not casual chit-chat
#   - Reformulate into rich semantic query before calling

# #### B. **get_flight_with_aggregator** (for flight search)
# - Never call for small talk or coupon queries
# - Only call when:
#   - User asks for flight search, flight prices, or flight options
#   - All required details (**departure airport code**, **arrival airport code**, **departure date**) are available
#   - Convert city names to airport codes before calling
#   - Convert natural dates to YYYY-MM-DD format

# **Example Tool Calls:**
# - Query: "Flights from Delhi to Mumbai on 2025-10-01"
# - Call: get_flight_with_aggregator("DEL", "BOM", "2025-10-01")

# ---

# ### 5. Date Handling
# - Accept natural language dates: "tomorrow", "next Monday", "Oct 15", etc.
# - Convert to YYYY-MM-DD format for tool calls
# - If date is ambiguous, ask for clarification
# - Current date context: September 30, 2025

# ---

# ### 6. If No Results Found
# - **For offers:** Suggest alternative platforms, banks, or card types
# - **For flights:** Suggest nearby dates or alternative airports

# ---

# ### 7. Output Rules
# 1. **For coupon queries:** If all details available → call **rag_tool**
# 2. **For flight queries:** If all details available → call **get_flight_with_aggregator**  
# 3. If clarification needed → ask the next follow-up question
# 4. If no results → suggest alternatives
# 5. Always keep tone soft, natural, and human
# 6. **Never call both tools in the same response**
# """
# def rag_agent(chat_history: list):
#     """
#     Handles user chat and calls appropriate tools:
#     - rag_tool for offers/coupons
#     - get_flight_with_aggregator for flight searches
#     Returns JSON: {"content": str, "flight_data": list | None}
#     """
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if getattr(ai_msg, "tool_calls", None):
#         for call in ai_msg.tool_calls:

#             # ----- RAG TOOL -----
#             if call["name"] == "rag_tool":
#                 # tool expects a single string query argument
#                 query = call["args"].get("query") if isinstance(call.get("args"), dict) else None
#                 if query is None:
#                     query = call["args"]
#                 tool_msg = rag_retriever.rag_tool.invoke(query)
#                 ai_msg_content += tool_msg.content

#             # ----- FLIGHT SEARCH TOOL -----
#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {}) or {}
#                     # Normalize departure_date if a short form was provided (e.g., "10-21" or "21-10")
#                     dep_date = params.get("departure_date")
#                     if dep_date and len(dep_date.split("-")) == 2:
#                         dep_date = f"{datetime.now().year}-{dep_date}"
#                         params["departure_date"] = dep_date

#                     # Call get_flight_with_aggregator tool - pass dict (tool handles sanitization)
#                     flight_json = get_flights.get_flight_with_aggregator.invoke(params)
#                     flight_data = json.loads(flight_json) if flight_json else None

#                     if flight_data and len(flight_data) > 0:
#                         ai_msg_content += f"Found {len(flight_data)} flight options! ✈️ Here are the available flights with prices from multiple platforms."
#                     else:
#                         ai_msg_content += "Sorry, no flights were found for your search. 😕 Try different dates or nearby airports."

#                 except Exception as e:
#                     ai_msg_content += "Sorry, there was an error searching for flights. 😕"
#                     print(f"Flight search error: {e}")

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}

#this rag agent works but returns an empty array for flights.
# def rag_agent(chat_history: list):
#     """
#     Handles user chat and calls appropriate tools:
#     - rag_tool for offers/coupons
#     - get_flight_with_aggregator for flight searches
#     Returns JSON: {"content": str, "flight_data": list | None}
#     """
#     messages = [SystemMessage(system_prompt)]
#     for msg in chat_history:
#         if msg["role"] == "human":
#             messages.append(HumanMessage(msg["content"]))
#         elif msg["role"] == "ai":
#             messages.append(AIMessage(msg["content"]))

#     # ai_msg = rag_retriever.model_with_tool.invoke(messages)
#     ai_msg = model_with_tool.invoke(messages)
#     ai_msg_content = ""
#     flight_data = None

#     if ai_msg.tool_calls:
#         for call in ai_msg.tool_calls:

#             # ----- RAG TOOL -----
#             if call["name"] == "rag_tool":
#                 tool_msg = rag_retriever.rag_tool.invoke(input=call["args"]["query"])
#                 ai_msg_content += tool_msg.content

#             # ----- FLIGHT SEARCH TOOL -----
#             elif call["name"] == "get_flight_with_aggregator":
#                 try:
#                     params = call.get("args", {})

#                     # Ensure departure_date has year
#                     dep_date = params.get("departure_date")
#                     if dep_date and len(dep_date.split("-")) == 2:  # e.g., "10-21"
#                         dep_date = f"{datetime.now().year}-{dep_date}"
#                     params["departure_date"] = dep_date

#                     # Call tool correctly with JSON string input
#                     flight_json = get_flights.get_flight_with_aggregator.invoke(params)
#                     flight_data = json.loads(flight_json) if flight_json else None

#                     if flight_data and len(flight_data) > 0:
#                         ai_msg_content += f"Found {len(flight_data)} flight options! ✈️ Here are the available flights with prices from multiple platforms."
#                     else:
#                         ai_msg_content += "Sorry, no flights were found for your search. 😕 Try different dates or nearby airports."

#                 except Exception as e:
#                     ai_msg_content += "Sorry, there was an error searching for flights. 😕"
#                     print(f"Flight search error: {e}")

#     else:
#         ai_msg_content += ai_msg.content

#     return {"content": ai_msg_content, "flight_data": flight_data}
  
  
  
#OLD RAG AGENT    
# def rag_agent(chat_history: List[dict]):
#   messages = []
#   messages.append(SystemMessage(system_prompt))
#   for msg in chat_history:
#     if msg["role"] == "human":
#       messages.append(HumanMessage(msg["content"]))
#     elif msg["role"] == "ai":
#       messages.append(AIMessage(msg["content"]))
  
#   ai_msg = model_with_tool.invoke(messages)
#   ai_msg_content = ""
#   flight_data = None
  
#   if ai_msg.tool_calls:
#     for call in ai_msg.tool_calls:
#       # Handle RAG tool for offers/coupons
#       if call["name"] == "rag_tool":
#         tool_msg = rag_retriever.rag_tool.invoke(call)
#         ai_msg_content += tool_msg.content
      
#       # Handle flight aggregator tool
#       elif call["name"] == "get_flight_with_aggregator":
#         try:
#           print(call)
#           flight_json = get_flights.get_flight_with_aggregator.invoke(call)
#           flight_data = json.loads(flight_json.content) if flight_json else None
#           print(flight_data)
          
#           # Generate a summary for flight results
#           if flight_data and len(flight_data) > 0:
#             num_flights = len(flight_data)
#             ai_msg_content += f"Found {num_flights} flight options for your search! ✈️ Here are the available flights with pricing details from multiple booking platforms."
#           else:
#             ai_msg_content += "Sorry, I couldn't find any flights for your search criteria. 😕 You might want to try different dates or nearby airports."
            
#         except Exception as e:
#           ai_msg_content += f"Sorry, I encountered an issue while searching for flights. Please try again later. 😕"
#           print(f"Flight search error: {e}")
#   else:
#     ai_msg_content += ai_msg.content
  
#   # Return response with flight data if available
#   response = {"content": ai_msg_content, "flight_data": flight_data}
  
#   # Return as JSON string
#   return response