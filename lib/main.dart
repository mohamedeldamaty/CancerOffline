import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'tflite_service.dart';

void main() {
  runApp(const EdgeAIApp());
}

class EdgeAIApp extends StatelessWidget {
  const EdgeAIApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Edge AI Offline',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorSchemeSeed: Colors.blue,
      ),
      home: const HomeScreen(),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ImagePicker _picker = ImagePicker();
  final TfliteService _tfliteService = TfliteService();

  File? _image;
  bool _isLoading = false;
  bool _hasResult = false;

  String label = '';
  double confidence = 0.0;
  List<double> probabilities = [];
  double inferenceTimeMs = 0.0;

  @override
  void initState() {
    super.initState();
    _tfliteService.loadModel();
  }

  Future<void> _pickImageAndRunInference() async {
    final XFile? picked =
    await _picker.pickImage(source: ImageSource.gallery);

    if (picked == null) return;

    setState(() {
      _image = File(picked.path);
      _isLoading = true;
      _hasResult = false;
    });

    final result =
    await _tfliteService.runInference(_image!);

    setState(() {
      label = result.label;
      confidence = result.confidence;
      probabilities = result.probabilities;
      inferenceTimeMs = result.inferenceTimeMs;
      _isLoading = false;
      _hasResult = true;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Edge AI – Offline Cancer Classifier'),
        centerTitle: true,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // IMAGE PREVIEW
            if (_image != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.file(
                  _image!,
                  height: 220,
                  fit: BoxFit.cover,
                ),
              )
            else
              Container(
                height: 220,
                decoration: BoxDecoration(
                  color: Colors.grey.shade200,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: const Center(
                  child: Icon(Icons.image, size: 80, color: Colors.grey),
                ),
              ),

            const SizedBox(height: 20),

            // LOADING STATE
            if (_isLoading)
              const Center(
                child: Column(
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 12),
                    Text('Running inference...'),
                  ],
                ),
              ),

            // RESULTS CARD
            if (_hasResult && !_isLoading) _buildResultCard(),

            const SizedBox(height: 24),

            // PICK IMAGE BUTTON
            ElevatedButton(
              onPressed: _pickImageAndRunInference,
              style: ElevatedButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 14),
              ),
              child: const Text(
                'Pick Image',
                style: TextStyle(fontSize: 16),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildResultCard() {
    return Card(
      elevation: 4,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(12),
      ),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Prediction: $label',
              style: const TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 10),

            Text(
              'Confidence: ${(confidence * 100).toStringAsFixed(2)}%',
            ),
            const Text(
              'Model certainty for the predicted class',
              style: TextStyle(fontSize: 12, color: Colors.grey),
            ),

            const SizedBox(height: 10),

            Text(
              'Inference Time: ${inferenceTimeMs.toStringAsFixed(2)} ms',
            ),
            const Text(
              'On-device execution time (excluding UI and image selection)',
              style: TextStyle(fontSize: 12, color: Colors.grey),
            ),

            const Divider(height: 24),

            const Text(
              'Class Probabilities',
              style: TextStyle(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 6),

            Text('Class 0 (Benign): ${probabilities[0].toStringAsFixed(6)}'),
            Text('Class 1 (Malignant): ${probabilities[1].toStringAsFixed(6)}'),

            const SizedBox(height: 6),
            const Text(
              'Softmax output of the neural network',
              style: TextStyle(fontSize: 12, color: Colors.grey),
            ),
          ],
        ),
      ),
    );
  }
}
