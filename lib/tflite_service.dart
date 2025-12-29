import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class InferenceResult {
  final String label;
  final double confidence;
  final List<double> probabilities;
  final double inferenceTimeMs;

  InferenceResult({
    required this.label,
    required this.confidence,
    required this.probabilities,
    required this.inferenceTimeMs,
  });
}

class TfliteService {
  Interpreter? _interpreter;
  bool _loaded = false;

  static const int inputSize = 224;
  static const List<String> labels = ['Benign', 'Malignant'];

  Future<void> loadModel() async {
    if (_loaded) return;

    _interpreter = await Interpreter.fromAsset(
      'assets/models/breast_cancer_model.tflite',
      options: InterpreterOptions()..threads = 2,
    );

    _loaded = true;
  }

  Future<InferenceResult> runInference(File imageFile) async {
    if (!_loaded || _interpreter == null) {
      throw Exception('Model not loaded');
    }

    final imageBytes = await imageFile.readAsBytes();
    final originalImage = img.decodeImage(imageBytes)!;

    final resizedImage = img.copyResize(
      originalImage,
      width: inputSize,
      height: inputSize,
    );

    final input = Float32List(1 * inputSize * inputSize * 3);
    int index = 0;

    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        final pixel = resizedImage.getPixel(x, y);
        input[index++] = pixel.r / 255.0;
        input[index++] = pixel.g / 255.0;
        input[index++] = pixel.b / 255.0;
      }
    }

    final output = List.generate(1, (_) => List.filled(2, 0.0));

    final stopwatch = Stopwatch()..start();
    _interpreter!.run(input.reshape([1, 224, 224, 3]), output);
    stopwatch.stop();

    final probs = output[0];
    final maxIdx = probs.indexOf(probs.reduce(max));

    return InferenceResult(
      label: labels[maxIdx],
      confidence: probs[maxIdx],
      probabilities: probs,
      inferenceTimeMs: stopwatch.elapsedMicroseconds / 1000.0,
    );
  }
}
