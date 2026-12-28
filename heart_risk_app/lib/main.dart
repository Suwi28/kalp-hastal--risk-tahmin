import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const HeartRiskApp());
}

class HeartRiskApp extends StatelessWidget {
  const HeartRiskApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Kalp Hastalığı Risk Tahmini',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF2E86AB)),
        useMaterial3: true,
      ),
      home: const RiskFormPage(),
    );
  }
}

class RiskFormPage extends StatefulWidget {
  const RiskFormPage({super.key});

  @override
  State<RiskFormPage> createState() => _RiskFormPageState();
}

class _RiskFormPageState extends State<RiskFormPage> {
  final _formKey = GlobalKey<FormState>();

  // Flask sunucusunun IP adresi (Bilgisayarının yerel IP'si)
  final String apiUrl = 'http://192.168.1.100:5000/predict';

  // Sayısal alanlar için controller'lar
  final _ageCtrl = TextEditingController(text: '54');
  final _trestbpsCtrl = TextEditingController(text: '130');
  final _cholCtrl = TextEditingController(text: '240');
  final _thalachCtrl = TextEditingController(text: '150');
  final _oldpeakCtrl = TextEditingController(text: '1.0');

  // Kategorik alanlar (varsayılan değerler)
  double _sex = 1;
  double _cp = 4;
  double _fbs = 0;
  double _restecg = 0;
  double _exang = 0;
  double _slope = 2;
  double _ca = 0;
  double _thal = 3;

  bool _loading = false;
  Map<String, dynamic>? _result;
  int? _elapsedMs;
  String? _error;

  Future<void> _predict() async {
    if (!_formKey.currentState!.validate()) return;

    setState(() {
      _loading = true;
      _error = null;
      _result = null;
      _elapsedMs = null;
    });

    final payload = {
      'age': double.parse(_ageCtrl.text.trim()),
      'sex': _sex,
      'cp': _cp,
      'trestbps': double.parse(_trestbpsCtrl.text.trim()),
      'chol': double.parse(_cholCtrl.text.trim()),
      'fbs': _fbs,
      'restecg': _restecg,
      'thalach': double.parse(_thalachCtrl.text.trim()),
      'exang': _exang,
      'oldpeak': double.parse(_oldpeakCtrl.text.trim().replaceAll(',', '.')),
      'slope': _slope,
      'ca': _ca,
      'thal': _thal,
    };

    try {
      final stopwatch = Stopwatch()..start();

      final response = await http
          .post(
            Uri.parse(apiUrl),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode(payload),
          )
          .timeout(const Duration(seconds: 8));

      stopwatch.stop();
      final ms = stopwatch.elapsedMilliseconds;
      debugPrint('Uçtan uca tahmin süresi: $ms ms');

      if (response.statusCode == 200) {
        setState(() {
          _result = jsonDecode(response.body);
          _elapsedMs = ms;
        });
      } else {
        setState(() => _error = 'Sunucu hatası: ${response.statusCode}');
      }
    } catch (e) {
      setState(() => _error =
          'Bağlantı hatası: Flask sunucusunun çalıştığından ve aynı Wi-Fi ağında olduğunuzdan emin olun.');
    } finally {
      setState(() => _loading = false);
    }
  }

  Widget _numField(String label, TextEditingController ctrl, String hint) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: TextFormField(
        controller: ctrl,
        keyboardType: const TextInputType.numberWithOptions(decimal: true),
        decoration: InputDecoration(
          labelText: label,
          hintText: hint,
          border: const OutlineInputBorder(),
          isDense: true,
        ),
        validator: (v) {
          if (v == null || v.trim().isEmpty) return 'Bu alan boş bırakılamaz';
          if (double.tryParse(v.trim().replaceAll(',', '.')) == null) {
            return 'Geçerli bir sayı girin';
          }
          return null;
        },
      ),
    );
  }

  Widget _dropField(String label, double value, Map<double, String> items,
      ValueChanged<double?> onChanged) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: DropdownButtonFormField<double>(
        initialValue: value,
        isExpanded: true,
        decoration: InputDecoration(
          labelText: label,
          border: const OutlineInputBorder(),
          isDense: true,
        ),
        items: items.entries
            .map((e) => DropdownMenuItem(value: e.key, child: Text(e.value)))
            .toList(),
        onChanged: onChanged,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Kalp Hastalığı Risk Tahmini'),
        backgroundColor: const Color(0xFF2E86AB),
        foregroundColor: Colors.white,
      ),
      body: Form(
        key: _formKey,
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            const Text(
              'Temel Bilgiler',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 10),
            _numField('Yaş (age)', _ageCtrl, 'Örn: 54'),
            _dropField(
              'Cinsiyet (sex)',
              _sex,
              {1: 'Erkek (1)', 0: 'Kadın (0)'},
              (v) => setState(() => _sex = v!),
            ),
            _dropField(
              'Göğüs Ağrısı Tipi (cp)',
              _cp,
              {
                1: 'Tipik Anjina (1)',
                2: 'Atipik Anjina (2)',
                3: 'Anjinal Olmayan (3)',
                4: 'Asemptomatik (4)',
              },
              (v) => setState(() => _cp = v!),
            ),
            _numField('Dinlenme Kan Basıncı (trestbps, mm Hg)', _trestbpsCtrl,
                'Örn: 130'),
            _numField('Serum Kolesterolü (chol, mg/dl)', _cholCtrl, 'Örn: 240'),
            _numField('Maksimum Kalp Hızı (thalach)', _thalachCtrl, 'Örn: 150'),
            const SizedBox(height: 6),
            Card(
              elevation: 0,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(8),
                side: BorderSide(color: Colors.grey.shade300),
              ),
              child: ExpansionTile(
                title: const Text(
                  'Gelişmiş / Klinik Detaylar (İsteğe Bağlı)',
                  style: TextStyle(fontSize: 14, fontWeight: FontWeight.w600),
                ),
                subtitle: const Text(
                  'Varsayılan değerler hazırdır, dilerseniz düzenleyin',
                  style: TextStyle(fontSize: 12),
                ),
                childrenPadding: const EdgeInsets.fromLTRB(12, 8, 12, 4),
                children: [
                  _dropField(
                    'Açlık Kan Şekeri > 120 (fbs)',
                    _fbs,
                    {0: 'Hayır (0)', 1: 'Evet (1)'},
                    (v) => setState(() => _fbs = v!),
                  ),
                  _dropField(
                    'Dinlenme EKG (restecg)',
                    _restecg,
                    {
                      0: 'Normal (0)',
                      1: 'ST-T Anormalliği (1)',
                      2: 'Hipertrofi (2)',
                    },
                    (v) => setState(() => _restecg = v!),
                  ),
                  _dropField(
                    'Egzersize Bağlı Anjina (exang)',
                    _exang,
                    {0: 'Hayır (0)', 1: 'Evet (1)'},
                    (v) => setState(() => _exang = v!),
                  ),
                  _numField('ST Depresyonu (oldpeak)', _oldpeakCtrl, 'Örn: 1.0'),
                  _dropField(
                    'ST Segmenti Eğimi (slope)',
                    _slope,
                    {
                      1: 'Yükselen (1)',
                      2: 'Düz (2)',
                      3: 'Alçalan (3)',
                    },
                    (v) => setState(() => _slope = v!),
                  ),
                  _dropField(
                    'Ana Damar Sayısı (ca)',
                    _ca,
                    {0: '0', 1: '1', 2: '2', 3: '3'},
                    (v) => setState(() => _ca = v!),
                  ),
                  _dropField(
                    'Talasemi (thal)',
                    _thal,
                    {
                      3: 'Normal (3)',
                      6: 'Sabit Kusur (6)',
                      7: 'Geri Döndürülebilir (7)',
                    },
                    (v) => setState(() => _thal = v!),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            ElevatedButton.icon(
              onPressed: _loading ? null : _predict,
              icon: _loading
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.favorite),
              label: Text(_loading ? 'Hesaplanıyor...' : 'Riski Hesapla'),
              style: ElevatedButton.styleFrom(
                backgroundColor: const Color(0xFF2E86AB),
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(vertical: 14),
              ),
            ),
            const SizedBox(height: 16),
            if (_error != null)
              Card(
                color: Colors.red.shade50,
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child:
                      Text(_error!, style: const TextStyle(color: Colors.red)),
                ),
              ),
            if (_result != null)
              Card(
                color: _result!['risk'] == 1
                    ? Colors.red.shade50
                    : Colors.green.shade50,
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    children: [
                      Text(
                        _result!['risk'] == 1 ? 'YÜKSEK RİSK' : 'DÜŞÜK RİSK',
                        style: TextStyle(
                          fontSize: 22,
                          fontWeight: FontWeight.bold,
                          color: _result!['risk'] == 1
                              ? Colors.red.shade800
                              : Colors.green.shade800,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        'Tahmini Risk Olasılığı: %${_result!['olasilik']}',
                        style: const TextStyle(
                            fontSize: 16, fontWeight: FontWeight.w600),
                      ),
                      if (_elapsedMs != null) ...[
                        const SizedBox(height: 4),
                        Text(
                          'Yanıt Süresi: $_elapsedMs ms',
                          style: const TextStyle(
                              fontSize: 13, color: Colors.black54),
                        ),
                      ],
                      const SizedBox(height: 8),
                      const Text(
                        'Uyarı: Bu sonuç tıbbi tanı yerine geçmez; kesin değerlendirme için uzman hekime başvurunuz.',
                        textAlign: TextAlign.center,
                        style: TextStyle(fontSize: 12, color: Colors.black87),
                      ),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}