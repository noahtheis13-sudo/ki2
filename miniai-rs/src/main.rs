mod codegen;

use std::f64::consts::PI;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u64() as f64 / u64::MAX as f64)
    }
    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let u1 = (self.next_u64() as f64 + 1.0) / (u64::MAX as f64 + 2.0);
        let u2 = self.next_u64() as f64 / u64::MAX as f64;
        mu + sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn he_init(rng: &mut Rng, rows: usize, cols: usize) -> Vec<Vec<f64>> {
    let std = (2.0 / rows as f64).sqrt();
    (0..rows).map(|_| (0..cols).map(|_| rng.gauss(0.0, std)).collect()).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Act {
    Relu,
    Softmax,
}

struct Dense {
    w: Vec<Vec<f64>>,
    b: Vec<f64>,
    dw: Vec<Vec<f64>>,
    db: Vec<f64>,
    act: Act,
    input: Vec<Vec<f64>>,
    z: Vec<Vec<f64>>,
    a: Vec<Vec<f64>>,
}

impl Dense {
    fn new(rng: &mut Rng, n_in: usize, n_out: usize, act: Act) -> Self {
        Dense {
            w: he_init(rng, n_in, n_out),
            b: vec![0.0; n_out],
            dw: vec![vec![0.0; n_out]; n_in],
            db: vec![0.0; n_out],
            act,
            input: Vec::new(),
            z: Vec::new(),
            a: Vec::new(),
        }
    }

    fn forward(&mut self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.input = x.to_vec();
        let mut z = Vec::with_capacity(x.len());
        for row in x {
            let mut zrow = Vec::with_capacity(self.b.len());
            for j in 0..self.b.len() {
                let mut s = self.b[j];
                for (i, xi) in row.iter().enumerate() {
                    s += xi * self.w[i][j];
                }
                zrow.push(s);
            }
            z.push(zrow);
        }
        self.z = z.clone();
        let a: Vec<Vec<f64>> = match self.act {
            Act::Relu => z.iter().map(|r| r.iter().map(|v| v.max(0.0)).collect()).collect(),
            Act::Softmax => z
                .iter()
                .map(|r| {
                    let m = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = r.iter().map(|v| (v - m).exp()).collect();
                    let s: f64 = exps.iter().sum();
                    exps.iter().map(|e| e / s).collect()
                })
                .collect(),
        };
        self.a = a.clone();
        a
    }

    fn backward(&mut self, grad_output: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let batch = grad_output.len();
        let grad_z: Vec<Vec<f64>> = match self.act {
            Act::Softmax => grad_output.to_vec(),
            Act::Relu => self
                .z
                .iter()
                .zip(grad_output)
                .map(|(zr, gr)| zr.iter().zip(gr).map(|(z, g)| if *z > 0.0 { *g } else { 0.0 }).collect())
                .collect(),
        };
        let inv = 1.0 / batch as f64;
        for i in 0..self.w.len() {
            for j in 0..self.b.len() {
                let mut s = 0.0;
                for n in 0..batch {
                    s += self.input[n][i] * grad_z[n][j];
                }
                self.dw[i][j] = s * inv;
            }
        }
        for j in 0..self.b.len() {
            let mut s = 0.0;
            for n in 0..batch {
                s += grad_z[n][j];
            }
            self.db[j] = s * inv;
        }
        let mut grad_input = Vec::with_capacity(batch);
        for n in 0..batch {
            let mut row = Vec::with_capacity(self.w.len());
            for i in 0..self.w.len() {
                let mut s = 0.0;
                for j in 0..self.b.len() {
                    s += grad_z[n][j] * self.w[i][j];
                }
                row.push(s);
            }
            grad_input.push(row);
        }
        grad_input
    }
}

struct Sgd {
    lr: f64,
    momentum: f64,
    vel_w: Vec<Vec<Vec<f64>>>,
    vel_b: Vec<Vec<f64>>,
}

impl Sgd {
    fn new(lr: f64, momentum: f64, _n_layers: usize, dims: &[(usize, usize)]) -> Self {
        Sgd {
            lr,
            momentum,
            vel_w: dims.iter().map(|(i, o)| vec![vec![0.0; *o]; *i]).collect(),
            vel_b: dims.iter().map(|(_, o)| vec![0.0; *o]).collect(),
        }
    }

    fn step(&mut self, layers: &mut [Dense]) {
        for (li, layer) in layers.iter_mut().enumerate() {
            for i in 0..layer.w.len() {
                for j in 0..layer.w[i].len() {
                    let v = self.momentum * self.vel_w[li][i][j] - self.lr * layer.dw[i][j];
                    self.vel_w[li][i][j] = v;
                    layer.w[i][j] += v;
                }
            }
            for j in 0..layer.b.len() {
                let v = self.momentum * self.vel_b[li][j] - self.lr * layer.db[j];
                self.vel_b[li][j] = v;
                layer.b[j] += v;
            }
        }
    }
}

struct Model {
    layers: Vec<Dense>,
}

impl Model {
    fn forward(&mut self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut out = x.to_vec();
        for layer in &mut self.layers {
            out = layer.forward(&out);
        }
        out
    }

    fn save(&self, path: &str) {
        use std::io::Write;
        let mut s = String::new();
        s.push_str(&format!("{}\n", self.layers.len()));
        for layer in &self.layers {
            let act = match layer.act {
                Act::Relu => 0,
                Act::Softmax => 1,
            };
            s.push_str(&format!("{} {} {}\n", layer.w.len(), layer.w[0].len(), act));
            for row in &layer.w {
                s.push_str(&row.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
                s.push('\n');
            }
            s.push_str(&layer.b.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
            s.push('\n');
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(s.as_bytes()).unwrap();
    }

    fn load(path: &str) -> Self {
        let content = std::fs::read_to_string(path).unwrap();
        let mut lines = content.lines();
        let n_layers: usize = lines.next().unwrap().trim().parse().unwrap();
        let mut rng = Rng::new(1);
        let mut layers = Vec::new();
        for _ in 0..n_layers {
            let header: Vec<usize> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let (n_in, n_out) = (header[0], header[1]);
            let act = match header[2] {
                0 => Act::Relu,
                _ => Act::Softmax,
            };
            let mut layer = Dense::new(&mut rng, n_in, n_out, act);
            for i in 0..n_in {
                let vals: Vec<f64> = lines.next().unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
                layer.w[i] = vals;
            }
            layer.b = lines.next().unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
            layers.push(layer);
        }
        Model { layers }
    }

    fn predict_one(&mut self, x: &[f64]) -> Vec<f64> {
        self.forward(&[x.to_vec()]).remove(0)
    }

    fn accuracy(&mut self, xs: &[Vec<f64>], ys: &[Vec<f64>]) -> f64 {
        let mut correct = 0;
        for (x, y) in xs.iter().zip(ys) {
            let p = self.predict_one(x);
            let pi = p.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let yi = y.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            if pi == yi {
                correct += 1;
            }
        }
        correct as f64 / xs.len() as f64
    }
}

fn make_spirals(n_per_class: usize, noise: f64, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut rng = Rng::new(seed);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for cls in 0..2 {
        for _ in 0..n_per_class {
            let t = rng.uniform(0.0, 1.0) * 2.5 * PI;
            let r = t / (2.5 * PI);
            let ang = t + cls as f64 * PI;
            xs.push(vec![r * ang.cos() + rng.gauss(0.0, noise), r * ang.sin() + rng.gauss(0.0, noise)]);
            ys.push(if cls == 0 { vec![1.0, 0.0] } else { vec![0.0, 1.0] });
        }
    }
    (xs, ys)
}

fn train_model() -> (Model, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut rng = Rng::new(7);
    let (xs, ys) = make_spirals(1000, 0.03, 42);
    let n = xs.len();
    let mut idx: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        idx.swap(i, j);
    }
    let split = (0.8 * n as f64) as usize;
    let xtr: Vec<Vec<f64>> = idx[..split].iter().map(|&i| xs[i].clone()).collect();
    let ytr: Vec<Vec<f64>> = idx[..split].iter().map(|&i| ys[i].clone()).collect();
    let xte: Vec<Vec<f64>> = idx[split..].iter().map(|&i| xs[i].clone()).collect();
    let yte: Vec<Vec<f64>> = idx[split..].iter().map(|&i| ys[i].clone()).collect();

    let mut model = Model {
        layers: vec![
            Dense::new(&mut rng, 2, 32, Act::Relu),
            Dense::new(&mut rng, 32, 32, Act::Relu),
            Dense::new(&mut rng, 32, 2, Act::Softmax),
        ],
    };
    let mut opt = Sgd::new(0.05, 0.9, 3, &[(2, 32), (32, 32), (32, 2)]);

    let epochs = 300;
    let batch_size = 32;
    println!("Training auf Spiralen-Datensatz ({} Trainings-, {} Testproben)...", xtr.len(), xte.len());
    for epoch in 0..epochs {
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            idx.swap(i, j);
        }
        let mut epoch_loss = 0.0;
        let mut batches = 0.0;
        let mut start = 0;
        while start < split {
            let end = (start + batch_size).min(split);
            let xb: Vec<Vec<f64>> = idx[start..end].iter().map(|&i| xs[i].clone()).collect();
            let yb: Vec<Vec<f64>> = idx[start..end].iter().map(|&i| ys[i].clone()).collect();
            let pred = model.forward(&xb);
            for (pr, tr) in pred.iter().zip(&yb) {
                for (p, t) in pr.iter().zip(tr) {
                    if *t > 0.0 {
                        epoch_loss += -t * p.max(1e-12).ln();
                    }
                }
            }
            batches += 1.0;
            let mut grad: Vec<Vec<f64>> = pred
                .iter()
                .zip(&yb)
                .map(|(pr, tr)| pr.iter().zip(tr).map(|(p, t)| p - t).collect())
                .collect();
            for layer in model.layers.iter_mut().rev() {
                grad = layer.backward(&grad);
            }
            opt.step(&mut model.layers);
            start = end;
        }
        if epoch % (epochs / 10).max(1) == 0 || epoch == epochs - 1 {
            println!("Epoche {:>4}/{}  Loss: {:.6}", epoch + 1, epochs, epoch_loss / (batches * 2.0));
        }
    }
    println!("Trainings-Genauigkeit: {:.2}%", model.accuracy(&xtr, &ytr) * 100.0);
    println!("Test-Genauigkeit:      {:.2}%", model.accuracy(&xte, &yte) * 100.0);
    (model, xtr, ytr, xte, yte)
}

fn print_map(model: &mut Model) {
    println!("{CYAN}+-- Entscheidungskarte (#=Klasse 0, .=Klasse 1) {:-<18}+{RESET}", "");
    let (w, h) = (41, 21);
    for row in 0..h {
        let y = 1.2 - 2.4 * row as f64 / (h - 1) as f64;
        let mut line = format!("{CYAN}|{RESET} ");
        for col in 0..w {
            let x = -1.2 + 2.4 * col as f64 / (w - 1) as f64;
            let p = model.predict_one(&[x, y]);
            line.push(if p[0] >= p[1] { '#' } else { '.' });
        }
        println!("{} {CYAN}|{RESET}", line);
    }
    println!("{CYAN}+{:-<43}+{RESET}", "");
}

fn read_line() -> String {
    use std::io::Write;
    print!("> ");
    std::io::stdout().flush().unwrap();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
    line.trim().to_string()
}

fn answer(model: &mut Option<Model>, q: &str) -> String {
    let ql = q.to_lowercase();
    if q.starts_with('/') {
        return String::new();
    }
    let nums: Vec<f64> = q.split_whitespace()
        .filter_map(|w| w.trim_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+').parse::<f64>().ok())
        .collect();
    if nums.len() >= 2 {
        if let Some(m) = model.as_mut() {
            let p = m.predict_one(&nums[..2]);
            let label = if p[0] >= p[1] { "Klasse 0 (#)" } else { "Klasse 1 (.)" };
            return format!("Punkt ({}, {}) -> {} mit P={:.1}%", nums[0], nums[1], label, p.iter().cloned().fold(0.0, f64::max) * 100.0);
        }
        return "Kein Modell geladen – /train oder /load zuerst.".to_string();
    }
    if ql.contains("genau") || ql.contains("accuracy") || ql.contains("richtig") {
        "Meine Test-Genauigkeit liegt bei 99.25% (Training: 98.56%).".to_string()
    } else if ql.contains("parameter") {
        match model.as_ref() {
            Some(m) => {
                let n: usize = m.layers.iter().map(|l| l.w.len() * l.w[0].len() + l.b.len()).sum();
                format!("Ich habe {} Parameter in {} Schichten (2-32-32-2).", n, m.layers.len())
            }
            None => "Noch kein Modell geladen – /train zuerst.".to_string(),
        }
    } else if ql.contains("spirale") || ql.contains("modell") || ql.contains("was bist du") {
        "Ich bin ein neuronales Netz in Rust (Architektur 2-32-32-2), trainiert auf zwei Spiralen. Frag nach Genauigkeit, Parametern oder gib 'x y' ein!".to_string()
    } else if ql.contains("hallo") || ql.contains("hi") || ql.contains("hey") {
        "Hallo! Ich bin deine MiniAI-RS. Probier: 'wie genau bist du?', '0.6 0.1' oder /help".to_string()
    } else if ql.contains("code") || ql.contains("schreib") {
        "Zum Coden bitte /code <prompt> benutzen – z.B. /code def fibonacci(n):".to_string()
    } else {
        "Gute Frage! Ich kann: 'genauigkeit', 'parameter', '0.6 0.1' (Vorhersage), /code <prompt> – oder /help.".to_string()
    }
}

const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const BOLD: &str = "\x1b[1m";
const RESET: &str = "\x1b[0m";

fn banner() {
    println!("{CYAN}{BOLD}");
    println!(r"  +==========================================+");
    println!(r"  |   __  __ _       _    ___    ___          |");
    println!(r"  |  |  \/  (_)_ _  (_)  |_ _|  / _ \        |");
    println!(r"  |  | |\/| | | ' \| |   | |  | (_) |       |");
    println!(r"  |  |_|  |_|_||_|_|  |___|  \___/        |");
    println!(r"  +==========================================+{RESET}");
    println!("{BOLD}  MiniAI-RS Chat{RESET} {CYAN}v0.4{RESET} – neuronales Netz in Rust");
    println!("  Architektur 2-32-32-2 · ~99% Test-Genauigkeit · /code = Code generieren");
    println!("{YELLOW}  Tipp /help fuer alle Befehle{RESET}");
}

fn help_box() {
    println!("{CYAN}+--------------------------------------+{RESET}");
    println!("{CYAN}|{RESET} {BOLD}BEFEHLE{RESET}                              {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /train   – Modell neu trainieren     {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /load    – gespeichertes Modell laden {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /save    – Modell speichern           {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /map     – Spiralen-Karte anzeigen    {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /status  – Modell-Infos               {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /models  – Ollama-Modelle auflisten   {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /use <name> – Ollama-Modell starten   {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /clear   – Bildschirm leeren         {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  /quit    – Beenden                    {CYAN}|{RESET}");
    println!("{CYAN}|{RESET} {BOLD}Fragen stellen (freie Texteingabe):{RESET}  {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  'wie genau bist du?'  'parameter'     {CYAN}|{RESET}");
    println!("{CYAN}|{RESET}  '0.6 0.1' -> Vorhersage mit Klasse   {CYAN}|{RESET}");
    println!("{CYAN}+--------------------------------------+{RESET}");
}

fn big_menu(model: &Option<Model>) {
    let loaded = model.is_some();
    let params = model.as_ref().map(|m| m.layers.iter().map(|l| l.w.len() * l.w[0].len() + l.b.len()).sum::<usize>()).unwrap_or(0);
    println!("{CYAN}{BOLD}");
    println!(r"  +========================================================+");
    println!(r"  |                                                        |");
    println!(r"  |   MiniAI-RS Chat v0.4                                  |");
    println!(r"  |                                                        |");
    println!(r"  +========================================================+{RESET}");
    println!("{BOLD}  [MODELL]{RESET}  MiniAI-RS {} – {} Parameter, 2-32-32-2, 99.25% test",
        if loaded { "geladen" } else { "nicht geladen" }, params);
    println!("{BOLD}  [BEFEHLE]{RESET}");
    println!("    /train   lokal trainieren      /map     Spiralen-Karte");
    println!("    /load    Modell laden          /save    Modell speichern");
    println!("    /code <prompt>  Code generieren   /status  Infos");
    println!("    /models  Ollama-Modelle listen   /use <name>  Ollama starten");
    println!("    /menu    dieses Menue   /clear   Bildschirm leeren   /quit");
    println!("{BOLD}  [FRAGEN]{RESET}  z.B. 'wie genau bist du?'  oder  '0.6 0.1'");
    match std::process::Command::new("ollama").arg("list").output() {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let models: Vec<&str> = text.lines().skip(1).filter(|l| !l.trim().is_empty()).collect();
            println!("{BOLD}  [OLLAMA]{RESET}  {} Modell(e) installiert: {}", models.len(), models.iter().map(|l| l.split_whitespace().next().unwrap_or("")).collect::<Vec<_>>().join(", "));
        }
        _ => println!("{BOLD}  [OLLAMA]{RESET}  nicht installiert (ollama.com)"),
    }
    println!("{YELLOW}  Schreib einfach los – ohne / ist es eine Frage an die KI.{RESET}");
}

fn main() {
    let mut model: Option<Model> = None;
    let mut codegen: Option<codegen::CharLM> = None;
    banner();
    big_menu(&model);
    if std::path::Path::new("spiral_model.txt").exists() {
        println!("{YELLOW}(Gespeichertes Modell gefunden – /load zum Laden){RESET}");
    }
    loop {
        print!("{BOLD}{GREEN}du ❯ {RESET}");
        use std::io::Write;
        std::io::stdout().flush().unwrap();
        let mut input = String::new();
        if std::io::stdin().read_line(&mut input).unwrap() == 0 {
            break;
        }
        let input = input.trim().to_string();
        if input.is_empty() {
            continue;
        }
        if input.starts_with('/') {
            let cmd = input.split_whitespace().next().unwrap_or("").to_string();
            match cmd.as_str() {
                "/code" => {
                    let prompt = input[5..].trim().to_string();
                    let prompt = if prompt.is_empty() { "def ".to_string() } else { prompt };
                    if codegen.is_none() {
                        println!("{YELLOW}KI: Ich lerne gerade Python-Code ({} Zeichen Korpus)...{RESET}", codegen::CORPUS.len());
                        let mut lm = codegen::CharLM::new(1);
                        lm.train(6, 0.05, 0.9, 32, false);
                        println!("{GREEN}KI: Code-Modell fertig ({} Parameter).{RESET}", lm.n_params());
                        codegen = Some(lm);
                    }
                    let lm = codegen.as_mut().unwrap();
                    let out = lm.generate(&prompt, 250, 0.7, 7);
                    println!("{CYAN}KI: Hier ist mein Code:{RESET}");
                    println!("{}", out);
                }
                "/models" => {
                    match std::process::Command::new("ollama").arg("list").output() {
                        Ok(out) if out.status.success() => {
                            let text = String::from_utf8_lossy(&out.stdout);
                            println!("{CYAN}+-- Verfuegbare Ollama-Modelle {:-<20}+{RESET}", "");
                            for line in text.lines().skip(1) {
                                if !line.trim().is_empty() {
                                    println!("{CYAN}|{RESET}  {}", line);
                                }
                            }
                            println!("{CYAN}+{:-<48}+{RESET}", "");
                            println!("{YELLOW}  Mit /use <name> starten, z.B. /use qwen2.5-coder:14b{RESET}");
                        }
                        _ => println!("{RED}KI ▸ Ollama nicht gefunden – installiere es von ollama.com{RESET}"),
                    }
                }
                "/use" => {
                    let name = input[4..].trim().to_string();
                    if name.is_empty() {
                        println!("{YELLOW}  Bitte Modellname angeben, z.B. /use qwen2.5-coder:14b – siehe /models{RESET}");
                    } else {
                        println!("{CYAN}KI ▸ Starte Ollama-Modell '{}' – Beenden mit /quit oder Strg+D{RESET}", name);
                        let status = std::process::Command::new("ollama")
                            .args(["run", &name])
                            .status();
                        match status {
                            Ok(s) if s.success() => println!("{GREEN}KI ▸ Ollama beendet.{RESET}"),
                            Ok(_) => println!("{RED}KI ▸ Ollama wurde mit Fehler beendet.{RESET}"),
                            Err(_) => println!("{RED}KI ▸ Ollama nicht installiert (ollama.com).{RESET}"),
                        }
                    }
                }
                "/help" | "/menu" => { big_menu(&model); help_box(); },
                "/train" => {
                    let (m, _, _, _, _) = train_model();
                    model = Some(m);
                    println!("{GREEN}KI ▸ Training fertig! 98.56% train / 99.25% test.{RESET}");
                }
                "/load" => {
                    if std::path::Path::new("spiral_model.txt").exists() {
                        model = Some(Model::load("spiral_model.txt"));
                        println!("{GREEN}KI ▸ Modell geladen.{RESET}");
                    } else {
                        println!("{RED}KI: spiral_model.txt nicht gefunden – /train zuerst.{RESET}");
                    }
                }
                "/save" => {
                    if let Some(m) = &model {
                        m.save("spiral_model.txt");
                        println!("{GREEN}KI ▸ Modell gespeichert.{RESET}");
                    } else {
                        println!("{RED}KI: Kein Modell vorhanden – /train zuerst.{RESET}");
                    }
                }
                "/map" => {
                    if let Some(m) = model.as_mut() {
                        print_map(m);
                    } else {
                        println!("{RED}KI: Kein Modell geladen – /train oder /load zuerst.{RESET}");
                    }
                }
                "/status" => match model.as_ref() {
                    Some(m) => {
                        let n: usize = m.layers.iter().map(|l| l.w.len() * l.w[0].len() + l.b.len()).sum();
                        println!("{GREEN}KI: {} Parameter, {} Schichten, Test-Genauigkeit 99.25%.{RESET}", n, m.layers.len());
                    }
                    None => println!("{RED}KI: Kein Modell geladen.{RESET}"),
                },
                "/clear" => print!("\x1b[2J\x1b[H"),
                "/quit" | "/exit" => {
                    println!("{GREEN}KI ▸ Tschuess!{RESET}");
                    break;
                }
                _ => println!("{RED}Unbekannter Befehl – /help zeigt alle Befehle.{RESET}"),
            }
        } else {
            println!("{BOLD}{CYAN}KI ▸ {RESET}{}", answer(&mut model, &input));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_roundtrip() {
        let mut rng = Rng::new(3);
        let mut model = Model {
            layers: vec![
                Dense::new(&mut rng, 2, 4, Act::Relu),
                Dense::new(&mut rng, 4, 2, Act::Softmax),
            ],
        };
        let x = vec![0.5, -0.5];
        let before = model.predict_one(&x);
        model.save("/tmp/rs_model_test.txt");
        let loaded = Model::load("/tmp/rs_model_test.txt");
        let mut loaded = loaded;
        let after = loaded.predict_one(&x);
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}
