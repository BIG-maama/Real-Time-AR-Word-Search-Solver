#from ar_wordsearch.__main__ import main

#main([
#    "--source", "laptop",          # أو "phone" مع "--phone-url", "http://192.168.43.1:8080/video"
#    "--words", "words.txt",
#    "--debug",
#])


from ar_wordsearch.__main__ import main

USE_PHONE = True                                  # True = موبايل ، False = لابتوب
PHONE_URL = "http://192.168.43.1:8080/video"      # عنوان IP Webcam + /video

args = ["--words", "words.txt", "--debug"]
if USE_PHONE:
    args += ["--source", "phone", "--phone-url", PHONE_URL]
else:
    args += ["--source", "laptop"]

main(args)