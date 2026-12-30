
package com.example.kirikkemiktespiti

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.GravityCompat
import androidx.drawerlayout.widget.DrawerLayout
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.navigation.NavigationView
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.sqrt
import android.graphics.Canvas
import android.graphics.Paint

class MainActivity : AppCompatActivity() {

    private lateinit var drawerLayout: DrawerLayout
    private lateinit var navigationView: NavigationView
    private lateinit var toolbar: MaterialToolbar

    private lateinit var imageView: ImageView
    private lateinit var resultTextView: TextView
    private lateinit var resultTitle: TextView

    private lateinit var sampleCountInput: EditText
    private lateinit var groupResultTextView: TextView

    private lateinit var groupConfusionImageView: ImageView
    private lateinit var groupRocImageView: ImageView

    private lateinit var dashboardLayout: LinearLayout
    private lateinit var analysisLayout: LinearLayout
    private lateinit var labLayout: LinearLayout
    private lateinit var statsLayout: LinearLayout
    private lateinit var infoLayout: LinearLayout

    private lateinit var pageTitle: TextView
    private lateinit var pageSubtitle: TextView

    private lateinit var mobileInterpreter: Interpreter
    private lateinit var efficientInterpreter: Interpreter

    private var selectedBitmap: Bitmap? = null

    // Model güven eşikleri
    private fun getConfidenceThreshold(modelName: String): Float {
        return if (modelName == "MobileNetV2") {
            0.98110f
        } else {
            0.98498f
        }
    }

    private val imagePicker = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->

        uri?.let {
            selectedBitmap = contentResolver.openInputStream(it)?.use { input ->
                BitmapFactory.decodeStream(input)
            }

            if (selectedBitmap == null) {
                Toast.makeText(
                    this,
                    "Görsel yüklenemedi.",
                    Toast.LENGTH_SHORT
                ).show()
                return@let
            }

            imageView.setImageBitmap(selectedBitmap)

            resultTitle.text = "Görsel Seçildi"
            resultTitle.setTextColor(Color.parseColor("#0F172A"))

            resultTextView.text =
                "Analiz için MobileNetV2 veya EfficientNetB0 modelini seçebilirsiniz."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        drawerLayout = findViewById(R.id.drawerLayout)
        navigationView = findViewById(R.id.navigationView)
        toolbar = findViewById(R.id.toolbar)

        imageView = findViewById(R.id.imageView)
        resultTextView = findViewById(R.id.resultTextView)
        resultTitle = findViewById(R.id.resultTitle)

        sampleCountInput = findViewById(R.id.sampleCountInput)
        groupResultTextView = findViewById(R.id.groupResultTextView)

        groupConfusionImageView = findViewById(R.id.groupConfusionImageView)
        groupRocImageView = findViewById(R.id.groupRocImageView)

        dashboardLayout = findViewById(R.id.dashboardLayout)
        analysisLayout = findViewById(R.id.analysisLayout)
        labLayout = findViewById(R.id.labLayout)
        statsLayout = findViewById(R.id.statsLayout)
        infoLayout = findViewById(R.id.infoLayout)

        pageTitle = findViewById(R.id.pageTitle)
        pageSubtitle = findViewById(R.id.pageSubtitle)

        mobileInterpreter = Interpreter(
            loadModelFile("fracture_ood_mobilenetv2.tflite")
        )

        efficientInterpreter = Interpreter(
            loadModelFile("fracture_ood_efficientnetb0.tflite")
        )

        toolbar.setNavigationOnClickListener {
            drawerLayout.openDrawer(GravityCompat.START)
        }

        navigationView.setNavigationItemSelectedListener { item ->

            when (item.itemId) {
                R.id.nav_dashboard -> showPage("dashboard")
                R.id.nav_analysis -> showPage("analysis")
                R.id.nav_lab -> showPage("lab")
                R.id.nav_stats -> showPage("stats")
                R.id.nav_info -> showPage("info")
            }

            drawerLayout.closeDrawer(GravityCompat.START)
            true
        }

        findViewById<LinearLayout>(R.id.selectImageButton).setOnClickListener {
            imagePicker.launch("image/*")
        }

        findViewById<Button>(R.id.mobileNetButton).setOnClickListener {
            predictWithModel("MobileNetV2")
        }

        findViewById<Button>(R.id.efficientNetButton).setOnClickListener {
            predictWithModel("EfficientNetB0")
        }

        findViewById<Button>(R.id.compareButton).setOnClickListener {
            compareModels()
        }

        findViewById<Button>(R.id.groupMobileNetButton).setOnClickListener {
            runGroupPrediction("MobileNetV2")
        }

        showPage("dashboard")
    }

    private fun showPage(page: String) {

        dashboardLayout.visibility = View.GONE
        analysisLayout.visibility = View.GONE
        labLayout.visibility = View.GONE
        statsLayout.visibility = View.GONE
        infoLayout.visibility = View.GONE

        when (page) {

            "dashboard" -> {
                dashboardLayout.visibility = View.VISIBLE
                toolbar.title = "Kırık Kemik Tespiti"
            }

            "analysis" -> {
                analysisLayout.visibility = View.VISIBLE
                toolbar.title = "Görüntü Analizi"
            }

            "lab" -> {
                labLayout.visibility = View.VISIBLE
                toolbar.title = "Model Laboratuvarı"
            }

            "stats" -> {
                statsLayout.visibility = View.VISIBLE
                toolbar.title = "İstatistikler"
            }

            "info" -> {
                infoLayout.visibility = View.VISIBLE
                toolbar.title = "Proje Bilgileri"
            }
        }
    }

    private fun predictWithModel(modelName: String) {

        val bitmap = selectedBitmap

        if (bitmap == null) {
            Toast.makeText(
                this,
                "Önce bir görsel seçmelisin.",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val result = runPrediction(bitmap, modelName)

        when (result.label) {

            "KIRIK VAR" -> {
                resultTitle.text = "🔴 Kırık Tespit Edildi"
                resultTitle.setTextColor(Color.parseColor("#B91C1C"))
            }

            "KIRIK YOK" -> {
                resultTitle.text = "🟢 Kırık Tespit Edilmedi"
                resultTitle.setTextColor(Color.parseColor("#15803D"))
            }

            "RÖNTGEN DEĞİL" -> {
                resultTitle.text = "⚠️ Röntgen Görüntüsü Değil"
                resultTitle.setTextColor(Color.parseColor("#B45309"))
            }

            else -> {
                resultTitle.text = "⚠️ Tahmin Güvenilir Değil"
                resultTitle.setTextColor(Color.parseColor("#B45309"))
            }
        }

        resultTextView.text = """
            Model: ${result.modelName}

            Tahmin: ${result.label}
            Güven Skoru: %.2f%%

            Sonuç: ${result.risk}

            Bu sonuç yapay zeka destekli ön değerlendirme amacıyla sunulmuştur.
            Kesin tanı için uzman hekim değerlendirmesi gereklidir.
        """.trimIndent().format(result.confidence)
    }

    private fun compareModels() {

        val bitmap = selectedBitmap

        if (bitmap == null) {
            Toast.makeText(
                this,
                "Önce bir görsel seçmelisin.",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val mobileResult = runPrediction(bitmap, "MobileNetV2")
        val efficientResult = runPrediction(bitmap, "EfficientNetB0")

        resultTitle.text = "📊 Model Karşılaştırması"
        resultTitle.setTextColor(Color.parseColor("#2563EB"))

        resultTextView.text = """
            İki Model Karşılaştırması

            MobileNetV2:
            Tahmin: ${mobileResult.label}
            Güven Skoru: %.2f%%
            Sonuç: ${mobileResult.risk}

            -------------------------

            EfficientNetB0:
            Tahmin: ${efficientResult.label}
            Güven Skoru: %.2f%%
            Sonuç: ${efficientResult.risk}

            -------------------------

            Her iki modelin tahmin sonuçları yukarıda gösterilmiştir.

            Bu sonuçlar yapay zeka destekli ön değerlendirme
            amacıyla sunulmuştur. Kesin tanı için uzman
            hekim değerlendirmesi gereklidir.
        """.trimIndent().format(
            mobileResult.confidence,
            efficientResult.confidence
        )
    }

    private fun runPrediction(
        bitmap: Bitmap,
        modelName: String
    ): PredictionResult {

        val interpreter = if (modelName == "MobileNetV2") {
            mobileInterpreter
        } else {
            efficientInterpreter
        }

        val input = preprocessImage(bitmap, modelName)
        val output = Array(1) { FloatArray(3) }

        interpreter.run(input, output)

        val probabilities = output[0]

        val predictedIndex = probabilities.indices.maxByOrNull {
            probabilities[it]
        } ?: 0

        val confidence = probabilities[predictedIndex] * 100f

        val predictedLabel = when (predictedIndex) {
            0 -> "KIRIK YOK"
            1 -> "KIRIK VAR"
            2 -> "RÖNTGEN DEĞİL"
            else -> "Tahmin güvenilir değil"
        }

        val confidenceThreshold = getConfidenceThreshold(modelName)

        val finalLabel = if (
            probabilities[predictedIndex] < confidenceThreshold
        ) {
            "Tahmin güvenilir değil"
        } else {
            predictedLabel
        }

        val risk = when (finalLabel) {
            "KIRIK VAR" -> "Kırık Şüphesi"
            "KIRIK YOK" -> "Kırık Bulgusu Yok"
            "RÖNTGEN DEĞİL" -> "Röntgen Görüntüsü Değil"
            else -> "Belirsiz"
        }

        return PredictionResult(
            modelName = modelName,
            label = finalLabel,
            confidence = confidence,
            risk = risk,
            probabilities = probabilities.copyOf()
        )
    }

    private fun runGroupPrediction(modelName: String) {

        val countText = sampleCountInput.text.toString()

        if (countText.isBlank()) {
            Toast.makeText(
                this,
                "Lütfen 1-60 arası bir sayı gir.",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val requestedCount = countText.toIntOrNull()

        if (
            requestedCount == null ||
            requestedCount < 1 ||
            requestedCount > 60
        ) {
            Toast.makeText(
                this,
                "Sayı 1 ile 60 arasında olmalı.",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val fracturedFiles = assets.list("test_images/fractured")
            ?.filter {
                it.endsWith(".jpg", true) ||
                        it.endsWith(".jpeg", true) ||
                        it.endsWith(".png", true)
            } ?: emptyList()

        val notFracturedFiles = assets.list("test_images/not_fractured")
            ?.filter {
                it.endsWith(".jpg", true) ||
                        it.endsWith(".jpeg", true) ||
                        it.endsWith(".png", true)
            } ?: emptyList()

        if (fracturedFiles.isEmpty() || notFracturedFiles.isEmpty()) {
            Toast.makeText(
                this,
                "Test görselleri bulunamadı.",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val allImages = mutableListOf<Pair<String, Int>>()

        fracturedFiles.forEach {
            allImages.add("test_images/fractured/$it" to 1)
        }

        notFracturedFiles.forEach {
            allImages.add("test_images/not_fractured/$it" to 0)
        }

        val selectedImages = allImages.shuffled().take(requestedCount)

        // Triple:
        // first  = Gerçek sınıf
        // second = KIRIK VAR olasılığı
        // third  = Tahmin sınıfı (0, 1, 2 veya 3)
        val results = mutableListOf<Triple<Int, Float, Int>>()

        for ((path, actualLabel) in selectedImages) {

            val bitmap = assets.open(path).use { input ->
                BitmapFactory.decodeStream(input)
            } ?: continue

            val prediction = runPrediction(bitmap, modelName)

            // Güven eşiği uygulanmış nihai tahmin
            val predictedIndex = when (prediction.label) {
                "KIRIK YOK" -> 0
                "KIRIK VAR" -> 1
                "RÖNTGEN DEĞİL" -> 2
                else -> 3
            }

            results.add(
                Triple(
                    actualLabel,
                    prediction.probabilities[1],
                    predictedIndex
                )
            )
        }

        if (results.isEmpty()) {
            Toast.makeText(
                this,
                "Görseller işlenemedi.",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        var tp = 0
        var tn = 0
        var fp = 0
        var fn = 0

        // Gerçek KIRIK YOK satırı
        var notFracturedCorrect = 0
        var notFracturedPredictedAsFractured = 0
        var notFracturedPredictedAsNonXray = 0
        var notFracturedUncertain = 0

        // Gerçek KIRIK VAR satırı
        var fracturedPredictedAsNotFractured = 0
        var fracturedCorrect = 0
        var fracturedPredictedAsNonXray = 0
        var fracturedUncertain = 0

        for ((actual, fracturedScore, predictedIndex) in results) {

            // İkili değerlendirme:
            // 0.50 olasılık eşiği kullanılır.
            // Bu metrik güven eşiğinden bağımsızdır.
            val binaryPredicted = if (fracturedScore >= 0.5f) 1 else 0

            if (actual == 1 && binaryPredicted == 1) {
                tp++
            } else if (actual == 0 && binaryPredicted == 0) {
                tn++
            } else if (actual == 0 && binaryPredicted == 1) {
                fp++
            } else if (actual == 1 && binaryPredicted == 0) {
                fn++
            }

            // Güven eşiği uygulanmış üç sınıflı tahmin
            // 3 = Güvenilir olmayan tahmin
            when (actual) {

                0 -> {
                    when (predictedIndex) {
                        0 -> notFracturedCorrect++
                        1 -> notFracturedPredictedAsFractured++
                        2 -> notFracturedPredictedAsNonXray++
                        3 -> notFracturedUncertain++
                    }
                }

                1 -> {
                    when (predictedIndex) {
                        0 -> fracturedPredictedAsNotFractured++
                        1 -> fracturedCorrect++
                        2 -> fracturedPredictedAsNonXray++
                        3 -> fracturedUncertain++
                    }
                }
            }
        }

        val total = results.size

        val binaryAccuracy =
            ((tp + tn).toFloat() / total) * 100f

        // Belirsiz tahminler doğru kabul edilmez.
        val classificationAccuracy =
            ((notFracturedCorrect + fracturedCorrect).toFloat() / total) * 100f

        val uncertainCount =
            notFracturedUncertain + fracturedUncertain

        val uncertainRate =
            (uncertainCount.toFloat() / total) * 100f

        val precision = if (tp + fp > 0) {
            tp.toFloat() / (tp + fp)
        } else {
            0f
        }

        val recall = if (tp + fn > 0) {
            tp.toFloat() / (tp + fn)
        } else {
            0f
        }

        val f1Score = if (precision + recall > 0f) {
            2f * precision * recall / (precision + recall)
        } else {
            0f
        }

        val auc = calculateAuc(results)

        groupResultTextView.text = """
            Gerçek Test Değerlendirmesi

            Model: $modelName
            İşlenen Görsel: $total

            ÜÇ SINIFLI DEĞERLENDİRME
            Doğruluk: %.2f%%

            Belirsiz Tahmin: $uncertainCount
            Belirsiz Tahmin Oranı: %.2f%%

            İKİLİ KIRIK TESPİTİ DEĞERLENDİRMESİ
            Kırık Olasılığı Eşiği: 0.50
            Doğruluk: %.2f%%

            Precision: %.4f
            Recall: %.4f
            F1-Score: %.4f

            TP (Doğru Kırık): $tp
            TN (Doğru Kırık Yok): $tn
            FP (Yanlış Kırık): $fp
            FN (Gözden Kaçan Kırık): $fn

            ROC-AUC: ${auc?.let { "%.4f".format(it) } ?: "Hesaplanamadı (iki sınıf da gerekli)"}

            Güven Eşiği: ${getConfidenceThreshold(modelName)}

            Confusion Matrix:
            Gerçek sınıflar: KIRIK YOK / KIRIK VAR
            Tahmin sınıfları: KIRIK YOK / KIRIK VAR / RÖNTGEN DEĞİL / GÜVENİLİR DEĞİL

            Not: ROC-AUC, kırık olasılığı üzerinden iki gerçek sınıf
            arasında hesaplanmıştır. Bu testte RÖNTGEN DEĞİL
            sınıfına ait gerçek test görselleri bulunmamaktadır.
        """.trimIndent().format(
            classificationAccuracy,
            uncertainRate,
            binaryAccuracy,
            precision,
            recall,
            f1Score
        )

        // Dört tahmin sütunlu Confusion Matrix
        groupConfusionImageView.visibility = View.VISIBLE

        groupConfusionImageView.setImageBitmap(
            createConfusionMatrixBitmap(
                notFracturedCorrect,
                notFracturedPredictedAsFractured,
                notFracturedPredictedAsNonXray,
                notFracturedUncertain,
                fracturedPredictedAsNotFractured,
                fracturedCorrect,
                fracturedPredictedAsNonXray,
                fracturedUncertain
            )
        )

        // ROC grafiği
        if (auc != null) {

            groupRocImageView.visibility = View.VISIBLE

            groupRocImageView.setImageBitmap(
                createRocBitmap(results, auc)
            )

        } else {

            groupRocImageView.visibility = View.GONE
            groupRocImageView.setImageDrawable(null)
        }
    }

    private fun calculateAuc(
        results: List<Triple<Int, Float, Int>>
    ): Float? {

        val positives = results
            .filter { it.first == 1 }
            .map { it.second }

        val negatives = results
            .filter { it.first == 0 }
            .map { it.second }

        if (positives.isEmpty() || negatives.isEmpty()) {
            return null
        }

        var score = 0f

        for (p in positives) {
            for (n in negatives) {

                score += when {
                    p > n -> 1f
                    p == n -> 0.5f
                    else -> 0f
                }
            }
        }

        return score / (positives.size * negatives.size)
    }

    private fun createConfusionMatrixBitmap(
        notFracturedCorrect: Int,
        notFracturedPredictedAsFractured: Int,
        notFracturedPredictedAsNonXray: Int,
        notFracturedUncertain: Int,
        fracturedPredictedAsNotFractured: Int,
        fracturedCorrect: Int,
        fracturedPredictedAsNonXray: Int,
        fracturedUncertain: Int
    ): Bitmap {

        val bitmap = Bitmap.createBitmap(
            1400,
            700,
            Bitmap.Config.ARGB_8888
        )

        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.WHITE)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        paint.textAlign = Paint.Align.CENTER

        // Başlık
        paint.color = Color.parseColor("#0F172A")
        paint.textSize = 42f
        paint.isFakeBoldText = true

        canvas.drawText(
            "Confusion Matrix",
            700f,
            65f,
            paint
        )

        val left = 260f
        val top = 220f
        val cellWidth = 270f
        val cellHeight = 150f

        // Tahmin sütunları
        paint.textSize = 22f
        paint.isFakeBoldText = true
        paint.color = Color.parseColor("#334155")

        val headers = listOf(
            "KIRIK YOK",
            "KIRIK VAR",
            "NON_XRAY",
            "BELİRSİZ"
        )

        headers.forEachIndexed { index, header ->

            canvas.drawText(
                header,
                left + index * cellWidth + cellWidth / 2,
                175f,
                paint
            )
        }

        // Gerçek sınıf satırları
        paint.textSize = 26f

        canvas.drawText("GERÇEK", 115f, 290f, paint)
        canvas.drawText("KIRIK YOK", 115f, 325f, paint)

        canvas.drawText("GERÇEK", 115f, 440f, paint)
        canvas.drawText("KIRIK VAR", 115f, 475f, paint)

        val values = listOf(
            notFracturedCorrect,
            notFracturedPredictedAsFractured,
            notFracturedPredictedAsNonXray,
            notFracturedUncertain,

            fracturedPredictedAsNotFractured,
            fracturedCorrect,
            fracturedPredictedAsNonXray,
            fracturedUncertain
        )

        val colors = listOf(
            "#DCFCE7",
            "#FEE2E2",
            "#FEF3C7",
            "#E0E7FF",

            "#FEE2E2",
            "#DCFCE7",
            "#FEF3C7",
            "#E0E7FF"
        )

        var index = 0

        for (row in 0..1) {

            for (col in 0..3) {

                val cellLeft = left + col * cellWidth
                val cellTop = top + row * cellHeight

                paint.color = Color.parseColor(colors[index])

                canvas.drawRect(
                    cellLeft,
                    cellTop,
                    cellLeft + cellWidth,
                    cellTop + cellHeight,
                    paint
                )

                paint.color = Color.parseColor("#0F172A")
                paint.textSize = 48f
                paint.isFakeBoldText = true

                canvas.drawText(
                    values[index].toString(),
                    cellLeft + cellWidth / 2,
                    cellTop + 90f,
                    paint
                )

                index++
            }
        }

        paint.color = Color.parseColor("#475569")
        paint.textSize = 23f
        paint.isFakeBoldText = false

        canvas.drawText(
            "Satırlar: Gerçek sınıf  |  Sütunlar: Tahmin edilen sınıf",
            700f,
            680f,
            paint
        )

        return bitmap
    }

    private fun createRocBitmap(
        results: List<Triple<Int, Float, Int>>,
        auc: Float
    ): Bitmap {

        val bitmap = Bitmap.createBitmap(
            900,
            650,
            Bitmap.Config.ARGB_8888
        )

        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.WHITE)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        paint.color = Color.parseColor("#0F172A")
        paint.textSize = 42f
        paint.isFakeBoldText = true
        paint.textAlign = Paint.Align.CENTER

        canvas.drawText(
            "ROC Curve  AUC: ${"%.4f".format(auc)}",
            450f,
            70f,
            paint
        )

        val left = 100f
        val top = 120f
        val width = 700f
        val height = 420f

        // Eksenler
        paint.color = Color.parseColor("#CBD5E1")
        paint.strokeWidth = 4f

        canvas.drawLine(
            left,
            top + height,
            left + width,
            top + height,
            paint
        )

        canvas.drawLine(
            left,
            top,
            left,
            top + height,
            paint
        )

        // Referans çizgisi
        paint.color = Color.parseColor("#94A3B8")
        paint.strokeWidth = 3f

        canvas.drawLine(
            left,
            top + height,
            left + width,
            top,
            paint
        )

        val thresholds = (100 downTo 0).map {
            it / 100f
        }

        val points = mutableListOf<Pair<Float, Float>>()

        for (threshold in thresholds) {

            var tp = 0
            var tn = 0
            var fp = 0
            var fn = 0

            for ((actual, fracturedScore, _) in results) {

                val predicted = if (fracturedScore >= threshold) 1 else 0

                if (actual == 1 && predicted == 1) tp++
                else if (actual == 0 && predicted == 0) tn++
                else if (actual == 0 && predicted == 1) fp++
                else if (actual == 1 && predicted == 0) fn++
            }

            val tpr = if (tp + fn > 0) {
                tp.toFloat() / (tp + fn)
            } else {
                0f
            }

            val fpr = if (fp + tn > 0) {
                fp.toFloat() / (fp + tn)
            } else {
                0f
            }

            points.add(fpr to tpr)
        }

        // ROC eğrisi
        paint.color = Color.parseColor("#2563EB")
        paint.strokeWidth = 5f

        for (i in 0 until points.size - 1) {

            val x1 = left + points[i].first * width
            val y1 = top + height - points[i].second * height

            val x2 = left + points[i + 1].first * width
            val y2 = top + height - points[i + 1].second * height

            canvas.drawLine(
                x1,
                y1,
                x2,
                y2,
                paint
            )
        }

        // Eksen isimleri
        paint.color = Color.parseColor("#475569")
        paint.textSize = 26f
        paint.isFakeBoldText = false
        paint.textAlign = Paint.Align.CENTER

        canvas.drawText(
            "False Positive Rate",
            450f,
            610f,
            paint
        )

        canvas.save()

        canvas.rotate(
            -90f,
            35f,
            330f
        )

        canvas.drawText(
            "True Positive Rate",
            35f,
            330f,
            paint
        )

        canvas.restore()

        return bitmap
    }

    private fun preprocessImage(
        bitmap: Bitmap,
        modelName: String
    ): ByteBuffer {

        val resizedBitmap = Bitmap.createScaledBitmap(
            bitmap,
            224,
            224,
            true
        )

        val byteBuffer = ByteBuffer.allocateDirect(
            4 * 224 * 224 * 3
        )

        byteBuffer.order(ByteOrder.nativeOrder())

        for (y in 0 until 224) {

            for (x in 0 until 224) {

                val pixel = resizedBitmap.getPixel(x, y)

                val r = Color.red(pixel).toFloat()
                val g = Color.green(pixel).toFloat()
                val b = Color.blue(pixel).toFloat()

                if (modelName == "MobileNetV2") {

                    byteBuffer.putFloat((r / 127.5f) - 1.0f)
                    byteBuffer.putFloat((g / 127.5f) - 1.0f)
                    byteBuffer.putFloat((b / 127.5f) - 1.0f)

                } else {

                    byteBuffer.putFloat(r)
                    byteBuffer.putFloat(g)
                    byteBuffer.putFloat(b)
                }
            }
        }

        byteBuffer.rewind()

        return byteBuffer
    }

    private fun isProbablyXray(bitmap: Bitmap): Boolean {

        val resized = Bitmap.createScaledBitmap(
            bitmap,
            128,
            128,
            true
        )

        var colorDiffSum = 0.0
        var brightnessSum = 0.0

        val grayValues = mutableListOf<Double>()
        val histogram = IntArray(10)

        for (y in 0 until 128) {

            for (x in 0 until 128) {

                val pixel = resized.getPixel(x, y)

                val r = Color.red(pixel).toDouble()
                val g = Color.green(pixel).toDouble()
                val b = Color.blue(pixel).toDouble()

                val colorDiff =
                    (abs(r - g) + abs(r - b) + abs(g - b)) / 3.0

                colorDiffSum += colorDiff

                val gray = (r + g + b) / 3.0

                brightnessSum += gray
                grayValues.add(gray)

                val bin = ((gray / 255.0) * 9)
                    .toInt()
                    .coerceIn(0, 9)

                histogram[bin]++
            }
        }

        val totalPixels = 128 * 128

        val avgColorDiff = colorDiffSum / totalPixels
        val avgBrightness = brightnessSum / totalPixels

        val mean = grayValues.average()

        val variance = grayValues
            .map { (it - mean) * (it - mean) }
            .average()

        val contrast = sqrt(variance)

        val edgeRatio =
            (
                    histogram[0] +
                            histogram[1] +
                            histogram[8] +
                            histogram[9]
                    ).toDouble() / totalPixels

        if (avgColorDiff > 18) return false
        if (avgBrightness > 245 || avgBrightness < 5) return false
        if (contrast < 12) return false
        if (edgeRatio < 0.15) return false

        return true
    }

    private fun loadModelFile(modelName: String): ByteBuffer {

        val fileDescriptor = assets.openFd(modelName)

        val inputStream = FileInputStream(
            fileDescriptor.fileDescriptor
        )

        val fileChannel = inputStream.channel

        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    override fun onDestroy() {
        super.onDestroy()

        mobileInterpreter.close()
        efficientInterpreter.close()
    }

    data class PredictionResult(
        val modelName: String,
        val label: String,
        val confidence: Float,
        val risk: String,
        val probabilities: FloatArray
    )
}
