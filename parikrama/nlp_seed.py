"""Hand-written labelled complaints (Hindi / Hinglish / English).

SEED   -> added to training data so the classifier sees varied phrasing.
HOLDOUT-> never trained on; used only to report honest accuracy.
For the real product: replace/extend with real labelled MCD 311 complaints.
"""

SEED = {
    "overflow": [
        "Dustbin full hai, kachra sadak par aa gaya",
        "Bin is full and trash is spilling onto the road",
        "Kooda daan bhar ke bahar gir raha hai",
        "Overflowing garbage bin near the market",
        "Dhalao overflow ho gaya hai, badbu aa rahi hai",
        "Community bin overflowing for two days",
        "कूड़ेदान पूरा भर गया है और कचरा बाहर फैल रहा है",
        "डस्टबिन ओवरफ्लो हो रहा है",
        "कचरे का डिब्बा भरकर सड़क पर बिखर गया",
        "Garbage container is overflowing, stray dogs are spreading it",
        "Dumpster bhar gaya hai, koi khali nahi kar raha",
        "Trash spilling out of the bin near the park",
        "Bin ke bahar tak kachra faila hua hai",
        "Dhalao se kachra sadak tak aa gaya",
        "सार्वजनिक कूड़ादान भर चुका है",
        "Overflow hota hua dustbin gali ke kone par",
    ],
    "not_collected": [
        "No garbage pickup in our street this week",
        "Kachra gaadi kai dino se nahi aayi",
        "Safai karmchari nahi aaye, kachra pada hai",
        "Door to door collection has stopped in our colony",
        "Sanitation worker did not come to collect waste",
        "हमारी गली में कचरा उठाने कोई नहीं आया",
        "कई दिनों से कूड़ा नहीं उठाया गया",
        "कचरा गाड़ी आज भी नहीं आई",
        "Waste not picked up for a week",
        "Gaadi nahi aa rahi, ghar ke bahar kachra jama hai",
        "Collection vehicle skipped our lane again",
        "Hafte se kachra uthane wala nahi aaya",
        "Garbage is not being lifted from our area",
        "Kooda uthane wali gaadi roz miss ho rahi hai",
        "Pickup missed again today, waste piling up at home",
        "Mohalle mein safai nahi hui kai din se",
    ],
    "dumping": [
        "Someone dumped construction debris on the vacant plot",
        "Raat ko log khali plot mein kachra phenk jaate hain",
        "Illegal garbage dumping behind the school",
        "Malba sadak kinare daal diya gaya hai",
        "Truck se kachra nala mein phenka ja raha hai",
        "खाली जगह पर लोग गंदगी फेंक रहे हैं",
        "निर्माण का मलबा सड़क किनारे डाल दिया गया",
        "नाले के पास अवैध रूप से कचरा डाला गया",
        "Dumping of waste in the drain near my house",
        "Bina permission ke kachra gira gaye park ke paas",
        "Open plot ko logon ne kooda ghar bana liya hai",
        "Commercial waste being thrown on the roadside at night",
        "Kisi ne tempo se kachra sadak par khaali kiya",
        "Garbage thrown in the nala, it is blocked",
        "Khali plot par gandgi phenkna band karwao",
    ],
    "burning": [
        "Garbage is being set on fire every evening",
        "Kooda jalane se bahut dhuan ho raha hai",
        "Waste burning in open, smoke entering our homes",
        "Patte aur kachra jalaya ja raha hai colony mein",
        "कचरे में आग लगा दी गई है, धुआं फैल रहा है",
        "खुले में कूड़ा जलाया जा रहा है",
        "कचरे के ढेर में आग लगी है",
        "Open burning of trash near the park",
        "Kachre ke dher mein aag lagi hui hai",
        "Someone lit the garbage pile, thick smoke everywhere",
        "Plastic jalane se zehrila dhuan nikal raha hai",
        "Raat mein kachra jalate hain, saans lene mein dikkat",
        "Fire in the garbage heap by the road",
        "धुआं बहुत है क्योंकि कोई कचरा जला रहा है",
    ],
    "dead_animal": [
        "Dead dog lying on the road",
        "Mara hua kutta sadak par padha hai",
        "Dead cow on the roadside is stinking",
        "Gai ki laash sadak ke kinare padi hai",
        "सड़क पर मरा हुआ जानवर पड़ा है",
        "मरे हुए कुत्ते की बदबू आ रही है",
        "Carcass of an animal near the bus stop",
        "Mari hui billi nala ke paas padi hai",
        "Dead animal body needs to be removed urgently",
        "Janwar ki laash hatwao, badbu phail rahi hai",
        "गाय मरी पड़ी है सड़क के बीच",
        "Dead bird and rat near the garbage point",
        "Street par mara hua janwar do din se pada hai",
        "Animal carcass blocking the lane",
    ],
    "general_litter": [
        "Sadak par jagah jagah kachra faila hua hai",
        "Garbage and litter scattered all over the street",
        "Road ke kinare bahut gandgi aur kachra hai",
        "Litter everywhere near the bus stand",
        "सड़क पर हर तरफ कचरा बिखरा पड़ा है",
        "गली में बहुत गंदगी और कचरा फैला हुआ है",
        "Market ke bahar kachra hi kachra hai",
        "Lots of trash lying on the footpath",
        "Footpath par kooda jama hai, chalna mushkil hai",
        "Park ke saamne sadak par kachra pada hai",
        "Street is very dirty, garbage piled along the road",
        "इलाके में चारों ओर कूड़ा पड़ा है",
        "Gali mein kachre ka dher laga hai",
        "Garbage heaps on both sides of the road",
    ],
}

HOLDOUT = {
    "overflow": [
        "Public bin near the temple is overflowing badly",
        "Kachra daan poora bhar gaya hai, koi dekhne wala nahi",
        "कूड़ेदान से कचरा बाहर गिर रहा है",
    ],
    "not_collected": [
        "Our lane has not been cleaned for ten days",
        "Kachre wali gaadi is hafte ek baar bhi nahi aayi",
        "सफाई कर्मचारी कई दिन से नहीं आए",
    ],
    "dumping": [
        "Construction waste has been dumped near the nala",
        "Raat mein koi malba yahan phenk gaya",
        "सड़क किनारे कोई कचरा फेंक गया",
    ],
    "burning": [
        "Somebody is burning rubbish in the open ground",
        "Kachra jalne se aankhon mein jalan ho rahi hai",
        "कूड़े में आग लगाई गई है",
    ],
    "dead_animal": [
        "There is a dead calf near the crossing",
        "Sadak par mari hui gaay padi hai",
        "मरा हुआ कुत्ता सड़क पर पड़ा है",
    ],
    "general_litter": [
        "Too much garbage lying on the road near the hospital",
        "Hospital ke paas sadak par bahut kachra pada hai",
        "सड़क किनारे बहुत कूड़ा जमा है",
    ],
}


def flatten(d):
    texts, labels = [], []
    for label, items in d.items():
        for t in items:
            texts.append(t)
            labels.append(label)
    return texts, labels
