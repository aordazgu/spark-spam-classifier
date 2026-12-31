import org.apache.spark.SparkConf
import org.apache.spark.serializer.JavaSerializer
import Preprocessing.Document

// Framework-free tests keep the course build's only dependency Spark Core.
object Checks {
  var passed = 0
  def check(name: String)(expr: => Boolean): Unit = {
    require(expr, name)
    passed += 1
    println("PASS " + name)
  }
  def rejects(f: => Any): Boolean =
    try { f; false } catch { case _: IllegalArgumentException => true }
  def close(a: Double, b: Double) = math.abs(a-b) < 1e-10

  def main(args: Array[String]): Unit = {
    val a = Preprocessing.parse("0\ttrain\t0\tSpam\tbuy now buy")
    val b = Preprocessing.parse("1\ttrain\t1\tHam\tteam now")
    val c = Preprocessing.parse("2\ttrain\t2\tHam\tteam agenda")
    val fit = Array(a,b,c)
    val query = a.copy(id=4, split="validation", fold= -1)
    check("HTML terms and punctuation removed, short words retained") {
      Preprocessing.cleanText("A, to HTTPS! IMG spam12here").sameElements(Array("a","to","spam","here"))
    }
    check("term frequencies") { a.words == Map("buy" -> 2.0, "now" -> 1.0) }
    check("empty bow") { BagOfWords.compute(Array.empty[String]).isEmpty }
    check("invalid label") { rejects(Preprocessing.parse("0\ttrain\t0\tOther\tstuff")) }
    check("invalid fold") { rejects(Preprocessing.parse("0\ttest\t2\tHam\tstuff")) }
    check("reject empty documents") { rejects(Preprocessing.parse("0\ttest\t-1\tHam\t123")) }
    val idf = TFIDF.fit(fit)
    check("document frequency counts a repeated word once") {
      close(idf("buy"),math.log(3.0)) && close(idf("now"),math.log(1.5))
    }
    check("IDF cannot see validation") { rejects(TFIDF.fit(fit :+ query)) }
    check("IDF cannot see test") { rejects(TFIDF.fit(fit :+ query.copy(split="test"))) }
    check("out-of-vocabulary term ignored") { TFIDF.transform(Map("unseen" -> 1.0), idf).isEmpty }
    val u = KNN.unit(Map("x" -> 1.0, "y" -> 1.0))
    check("identical equal-weight coordinates contribute twice") {
      close(u.iterator.map { case (k,v) => v * u(k) }.sum, 1.0)
    }
    check("zero norm") { KNN.unit(Map("x" -> 0.0)).isEmpty }
    val idx = new KNN.Index(fit, None)
    check("nearest neighbor, tie and majority") {
      idx.predict(query, Array(1,2,3)).sameElements(Array("Spam","Ham","Ham"))
    }
    check("no shared terms falls back to majority") {
      idx.predict(query.copy(words=Map("other" -> 2.0)),Array(1)).head == "Ham"
    }
    check("equal similarities use training order") {
      new KNN.Index(Array(a,a.copy(label="Ham")), None).predict(query,Array(1)).head == "Spam"
    }
    check("invalid k") { rejects(idx.predict(query,Array(0))) }
    val scores = Evaluation.score(Array("Spam","Spam","Ham","Ham"),Array("Spam","Ham","Spam","Ham"))
    check("metrics and confusion") {
      scores == Evaluation.Counts(1,1,1,1) && scores.f1 == .5 && scores.accuracy == .5 &&
      scores.precision == .5 && scores.recall == .5
    }
    check("undefined precision") { Evaluation.Counts(0,0,1,1).precision == 0.0 }
    check("missing result fails") { rejects(Evaluation.score(Array("Ham"),Array.empty[String])) }
    check("F1 tie chooses smaller k") {
      Evaluation.choose(Array(query),Array(5 -> scores, 1 -> scores)) == 1
    }
    check("no test tuning") {
      rejects(Evaluation.choose(Array(query.copy(split="test")), Array(1 -> scores)))
    }
    val serializer = new JavaSerializer(new SparkConf(false)).newInstance()
    val restored = serializer.deserialize[KNN.Index](serializer.serialize(idx))
    check("Spark serializer round trip") {
      restored.predict(query,Array(1,3)).sameElements(idx.predict(query,Array(1,3)))
    }
    println(passed + " Scala checks passed")
  }
}
