import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:mobile_app/main.dart';

void main() {
  testWidgets('home screen offers QR image upload', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const QRXAIApp());

    expect(find.text('Upload QR Image'), findsOneWidget);
    expect(find.text('Scan QR Code'), findsOneWidget);
  });

  testWidgets('result screen presents the suspicious assessment', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: ResultScreen(
          result: {
            'prediction': 'Safe',
            'risk_category': 'Suspicious',
            'risk_level': 'Medium Risk',
            'risk_color': 'amber',
            'risk_score': 0.55,
            'url': 'https://example.com',
            'explanation': ['Moderate phishing indicators were identified.'],
            'recommendation': 'Check the sender before opening.',
          },
        ),
      ),
    );

    expect(find.text('Suspicious'), findsOneWidget);
    expect(find.text('Risk level: Medium Risk'), findsOneWidget);
    expect(find.textContaining('Model phishing score: 55.00%'), findsOneWidget);
    expect(find.byIcon(Icons.error_outline), findsOneWidget);
  });

  testWidgets('result screen infers suspicious category from legacy response', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: ResultScreen(
          result: {
            'prediction': 'Safe',
            'risk_level': 'Medium Risk',
            'risk_color': 'amber',
            'risk_score': 0.55,
            'url': 'https://example.com',
            'explanation': <String>[],
            'recommendation': 'Check the sender before opening.',
          },
        ),
      ),
    );

    expect(find.text('Suspicious'), findsOneWidget);
    expect(find.byIcon(Icons.error_outline), findsOneWidget);
  });
}
