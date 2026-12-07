use std::collections::HashMap;


struct Tokenizer {
    stoi: HashMap<char, usize>, // string-to-index
    itos: Vec<char>,            // index-to-string
}

impl Tokenizer {
    fn new(text: &str) -> Self {
        let mut itos: Vec<char> = text.chars().collect();
        itos.sort();
        itos.dedup();

        let mut stoi = HashMap::new();
        for (i, &ch) in itos.iter().enumerate() {
            stoi.insert(ch, i);
        }
        Self { stoi, itos }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut res: Vec<usize> = Vec::new();
        for ch in text.chars() {
            res.push(*self.stoi.get(&ch).unwrap_or(&0));
        }
        return res;
    }

    fn decode(&self, idx: Vec<usize>) -> String {
        let mut res: String = String::new();

        for i in idx {
            res.push(self.itos[i]);
        }
        return res;

    }
}

fn main() {
    let tokenizer: Tokenizer = Tokenizer::new("hello world");
    
    let encoded: Vec<usize> = tokenizer.encode("text");

    println!("{:?}", tokenizer.decode(encoded));
}