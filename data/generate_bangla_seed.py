"""
Generates a seed Bangla SMS spam/ham dataset.

NOTE: This is a hand-curated seed dataset built from common, well-known
patterns of Bangla SMS spam (lottery/prize scams, mobile recharge/offer
spam, bKash/Nagad fraud, loan/job scam texts) and natural Bangla ham
messages (personal, transactional/OTP-style, casual conversation).

This exists because no clean, freely re-downloadable Bangla SMS spam/ham
CSV was available in this sandbox (a suitable one exists on Mendeley Data
but requires manual sign-in download - see README for instructions on
swapping it in later for a stronger dataset).

The generator combines templates with slot-filling (names, amounts, links,
numbers) to produce realistic variation rather than repeating identical
strings, which would otherwise let the model "memorize" instead of learn
real patterns.
"""
import random
import csv

random.seed(42)

# ---------- SPAM TEMPLATES (Bangla) ----------
names = ["রহিম", "করিম", "সাকিব", "তানভীর", "রিয়া", "সুমাইয়া", "আরিফ", "নাফিস", "মেহেদী", "জাহিদ"]
amounts = ["৫০,০০০", "১,০০,০০০", "২৫,০০০", "৮০,০০০", "১০,০০০", "৫,০০,০০০", "৩০,০০০"]
companies = ["গ্রামীণফোন", "রবি", "বাংলালিংক", "এয়ারটেল", "বিকাশ", "নগদ", "টেলিটক"]
links = ["bit.ly/claim24", "tinyurl.com/win-now", "shorturl.at/prize1", "rb.gy/offer99", "cutt.ly/bonus2024"]
phone_numbers = ["01712345678", "01898765432", "01611223344", "01911002200", "01511667788"]

spam_templates = [
    "অভিনন্দন {name}! আপনি {company} লটারিতে {amount} টাকা জিতেছেন। দাবি করতে কল করুন {phone}",
    "আপনার নাম্বারে {amount} টাকা বোনাস পাঠানো হয়েছে! এখনই লিংকে ক্লিক করুন: {link}",
    "জরুরি বার্তা: আপনার বিকাশ একাউন্ট ভেরিফাই করতে এই নাম্বারে কল করুন {phone}, না হলে একাউন্ট বন্ধ হয়ে যাবে",
    "মাত্র {amount} টাকায় পাচ্ছেন ১ মাসের ফ্রি ইন্টারনেট! অফার নিতে {link} ভিজিট করুন",
    "আপনি বিনামূল্যে স্মার্টফোন জিতেছেন! এখনই {phone} নাম্বারে যোগাযোগ করুন",
    "{company} স্পেশাল অফার: আজই রিচার্জ করলে পাবেন ১০০% বোনাস। বিস্তারিত {link}",
    "নগদ একাউন্টে {amount} টাকা পেন্ডিং আছে। OTP শেয়ার করে কনফার্ম করুন এই নাম্বারে {phone}",
    "চাকরির সুযোগ! মাসে {amount} টাকা ইনকাম, ঘরে বসে কাজ। আবেদন করুন {link}",
    "আপনার সিম কার্ড আজ রাতে বন্ধ হয়ে যাবে। সচল রাখতে এখনই কল করুন {phone}",
    "লোন পেতে চান? কোনো জামানত ছাড়াই {amount} টাকা পর্যন্ত লোন পাবেন। যোগাযোগ {phone}",
    "শেষ সুযোগ! {company} এর মেগা অফারে ৫০% ছাড়। কিনুন এখনই {link}",
    "প্রিয় গ্রাহক, আপনি জ্যাকপট জিতেছেন {amount} টাকার। দাবি করতে রিপ্লাই দিন YES",
    "আপনার একাউন্টে সন্দেহজনক লেনদেন হয়েছে। যাচাই করতে পিন নাম্বার পাঠান এই নাম্বারে {phone}",
    "বিনামূল্যে মোবাইল ডাটা পেতে এখনই ক্লিক করুন {link}, অফার সীমিত সময়ের জন্য",
    "{name}, আপনার জন্য বিশেষ গিফট অপেক্ষা করছে। কালেক্ট করতে {link} এ যান",
    "এখনই বিনিয়োগ করুন মাত্র {amount} টাকা, প্রতিদিন ডাবল রিটার্ন গ্যারান্টিড! {link}",
    "আপনার নাম্বার লাকি ড্র তে সিলেক্ট হয়েছে। পুরস্কার {amount} টাকা পেতে কল করুন {phone}",
    "জিতে নিন আইফোন ১৫! শুধু এই লিংকে ক্লিক করে রেজিস্ট্রেশন করুন {link}",
]

# ---------- HAM TEMPLATES (Bangla) ----------
places = ["বাজারে", "অফিসে", "বাসায়", "স্কুলে", "ক্যাম্পাসে", "হাসপাতালে", "দোকানে"]
times = ["সন্ধ্যা ৬টায়", "সকাল ৯টায়", "দুপুর ২টায়", "রাত ৮টায়", "বিকেল ৫টায়"]
foods = ["ভাত", "বিরিয়ানি", "ইলিশ মাছ", "খিচুড়ি", "পিঠা"]

ham_templates = [
    "আজকে {time} {place} যাচ্ছি, তুমি আসবে?",
    "মা বলেছে রাতে {food} রান্না করবে, তাড়াতাড়ি বাসায় আসো",
    "কাল পরীক্ষা আছে, পড়াশোনা করছি এখন",
    "তোমার সাথে দেখা করতে চাই, কখন ফ্রি আছো?",
    "OTP: ৭৭২৯১৪ - এই কোডটি কাউকে শেয়ার করবেন না, এটি আপনার একাউন্ট ভেরিফিকেশনের জন্য",
    "আপনার অর্ডার #৪৫৭৮ সফলভাবে ডেলিভারি হয়েছে। ধন্যবাদ আমাদের সাথে থাকার জন্য",
    "এই মাসের বিদ্যুৎ বিল {amount} টাকা, পরিশোধের শেষ তারিখ ২৮ তারিখ",
    "ভাইয়া, কেমন আছেন? অনেকদিন কথা হয় না, একদিন দেখা করি",
    "আগামীকাল মিটিং {time}, সবাইকে জানিয়ে দিও",
    "তোমার পরীক্ষার রেজাল্ট কবে দিবে? খুব টেনশনে আছি",
    "আম্মু কেমন আছে? ওষুধ ঠিকমতো খাচ্ছে তো?",
    "অফিস থেকে ফিরতে দেরি হবে আজকে, চিন্তা করো না",
    "তোমার জন্মদিনের শুভেচ্ছা! অনেক অনেক ভালোবাসা",
    "কালকের ক্লাস ক্যান্সেল হয়ে গেছে, স্যার অসুস্থ",
    "ব্যাংক থেকে জানানো হচ্ছে, আপনার স্টেটমেন্ট রেডি হয়েছে, শাখায় এসে সংগ্রহ করুন",
    "তুই কি বাসায় আছিস? আমি একটু আসব এখন",
    "{place} {time} দেখা করি, কথা আছে জরুরি",
    "নতুন বছরের শুভেচ্ছা! তোমার পরিবারের সবাইকে নিয়ে ভালো থেকো",
    "তোমার ফোন নাম্বার চেঞ্জ হয়েছে নাকি? কল করলে পাচ্ছি না",
    "আজকে আবহাওয়া খুব খারাপ, ছাতা নিয়ে বের হইও",
    "প্রজেক্টের কাজ কতদূর হলো? ডেডলাইন তো কালকে",
    "তোমার বইটা আমার কাছে আছে, কবে নিতে আসবে?",
    "হ্যাপি অ্যানিভার্সারি! অনেক শুভকামনা তোমাদের জন্য",
    "রাস্তায় অনেক জ্যাম, পৌঁছাতে দেরি হবে",
    "তোমার শরীর এখন কেমন? ডাক্তার কি বলল?",
    "কাল অফিসে ছুটি, বাসায় থাকবো সারাদিন",
    "ভাবি কেমন আছেন? বাবু কেমন আছে?",
    "ট্রেনের টিকিট কাটা হয়েছে, যাত্রা শুরু হবে {time}",
    "তোর রেজাল্ট কবে বের হবে রে? খুব এক্সাইটেড",
    "চা খেতে চলো, অনেকদিন আড্ডা হয় না",
    "মিটিং এর মিনিটস মেইল করে দিয়েছি, চেক করে নিও",
    "আজকে রান্না করতে ইচ্ছা করছে না, বাইরে খেতে যাবে?",
    "তোমার পরীক্ষার প্রস্তুতি কেমন চলছে?",
    "আব্বু ফোন করেছিল, তাড়াতাড়ি বাসায় যেতে বলেছে",
]

def fill_template(t):
    return t.format(
        name=random.choice(names),
        amount=random.choice(amounts),
        company=random.choice(companies),
        link=random.choice(links),
        phone=random.choice(phone_numbers),
        place=random.choice(places),
        time=random.choice(times),
        food=random.choice(foods),
    )

rows = []

# Generate variations - more fills for ham since templates have fewer slots
# and fewer fills for spam since templates have more slots (more combinations)
for t in spam_templates:
    for _ in range(10):
        rows.append({"label": "spam", "text": fill_template(t)})

for t in ham_templates:
    for _ in range(8):
        rows.append({"label": "ham", "text": fill_template(t)})

# Deduplicate (some templates have no slots, so duplicates can occur)
seen = set()
unique_rows = []
for r in rows:
    key = (r["label"], r["text"])
    if key not in seen:
        seen.add(key)
        unique_rows.append(r)

random.shuffle(unique_rows)

with open("bangla_seed.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["label", "text"])
    writer.writeheader()
    writer.writerows(unique_rows)

print(f"Generated {len(unique_rows)} Bangla rows")
from collections import Counter
print(Counter(r["label"] for r in unique_rows))
