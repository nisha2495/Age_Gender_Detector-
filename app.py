import os, cv2, numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- 1. FOLDER DHOONDO ---
def find_folder():
    for base in [os.getcwd(), os.path.join(os.path.expanduser("~"), "Desktop"), os.path.join(os.path.expanduser("~"), "Downloads")]:
        for root, dirs, files in os.walk(base):
            photos = [f for f in files if f.endswith(".jpg") and f.count("_") >= 3]
            if len(photos) > 100:
                return root
    return None

# --- 2. TRAIN KARO ---
if not os.path.exists("age_model.h5") or not os.path.exists("gender_model.h5") or not os.path.exists("race_model.h5"):
    print("Training shuru... Thora wait karo...")
    folder = find_folder()
    X, y_age, y_gender, y_race = [], [], [], []
    for f in os.listdir(folder):
        try:
            p = f.split("_")
            age, gender, race = int(p[0]), int(p[1]), int(p[2])
            if age > 100 or race > 4: continue
            X.append(cv2.resize(cv2.imread(os.path.join(folder, f)), (64,64)))
            y_age.append(age); y_gender.append(gender); y_race.append(race)
        except: continue
    X = np.array(X)/255.0; y_age = np.array(y_age); y_gender = np.array(y_gender); y_race = to_categorical(np.array(y_race), 5)

    def make_model(last, out):
        m = Sequential([Conv2D(32,(3,3),activation='relu',input_shape=(64,64,3)), MaxPooling2D(2,2),
                        Conv2D(64,(3,3),activation='relu'), MaxPooling2D(2,2),
                        Conv2D(128,(3,3),activation='relu'), MaxPooling2D(2,2),
                        Flatten(), Dense(128,activation='relu'), Dropout(0.5), Dense(out,activation=last)])
        return m

    Xtr, Xte, ytr_age, yte_age = train_test_split(X, y_age, test_size=0.2, random_state=42)
    _, _, ytr_g, yte_g = train_test_split(X, y_gender, test_size=0.2, random_state=42)
    _, _, ytr_r, yte_r = train_test_split(X, y_race, test_size=0.2, random_state=42)

    # Age
    if not os.path.exists("age_model.h5"):
        age_m = make_model('linear', 1); age_m.compile(optimizer='adam', loss='mse', metrics=['mae'])
        age_m.fit(Xtr, ytr_age, validation_data=(Xte, yte_age), epochs=10, batch_size=32)
        age_m.save("age_model.h5")
        print("Age Model Ho Gaya!")

    # Gender - AB ZYADA ACHA, 15 EPOCHS + AUGMENTATION
    if not os.path.exists("gender_model.h5"):
        gen_m = make_model('sigmoid', 1); gen_m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        aug = ImageDataGenerator(rotation_range=15, horizontal_flip=True, brightness_range=[0.8, 1.2], zoom_range=0.1)
        gen_m.fit(aug.flow(Xtr, ytr_g, batch_size=32), validation_data=(Xte, yte_g), epochs=15, batch_size=32)
        gen_m.save("gender_model.h5")
        print("Gender Model Ho Gaya! Ab Larki ko Larki bolega!")

    # Race
    if not os.path.exists("race_model.h5"):
        race_m = make_model('softmax', 5); race_m.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        race_m.fit(Xtr, ytr_r, validation_data=(Xte, yte_r), epochs=10, batch_size=32)
        race_m.save("race_model.h5")
        print("Race Model Ho Gaya!")

    print("HO GAYA! Teenon model ban gaye!")

# --- 3. LIVE CAMERA ---
print("Camera khul raha hai... 'q' dabake band karna")
age_model = load_model("age_model.h5", compile=False)
gender_model = load_model("gender_model.h5", compile=False)
race_model = load_model("race_model.h5", compile=False)

races = ["White", "Black", "Asian", "Indian", "Others"]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face.detectMultiScale(gray, 1.3, 5)
    for (x,y,w,h) in faces:
        fimg = np.expand_dims(cv2.resize(frame[y:y+h, x:x+w], (64,64))/255.0, axis=0)
        age = int(age_model.predict(fimg, verbose=0)[0][0])
        g = gender_model.predict(fimg, verbose=0)[0][0]
        gender = "Female" if g > 0.5 else "Male"
        r = np.argmax(race_model.predict(fimg, verbose=0)[0])
        race = races[r]
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"{gender}, Age: {age}, {race}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow("Age + Gender + Race - Live", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release(); cv2.destroyAllWindows()